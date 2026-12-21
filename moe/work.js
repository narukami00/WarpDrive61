// The server injects this script only into the top-level local page.
;(() => {
 const token='__CONTROL__'
 const main=document.querySelector('main'),side=document.querySelector('aside')
 $('toggle').after($('modes'))
 $('status').after($('engineOpen'))
 side.append($('projects'))
 main.append($('workApp'))
 let project=null,mode=false,active=null,waiting=false,tab='files',preview=null,engine=null,enginePending=false
 let selected=localStorage.warpProject||'',lastRevision=-1,refreshTimer,requestID=0
 const defaults=()=>({mode:'plan',budget:'256',tokens:4096,steps:20,minutes:20,repair:true,allowed:[],requirements:[]})
 let config=defaults()
 const running=()=>!!active
 const ask=async(action,body={})=>{
   const res=await fetch('/control/'+action,{method:'POST',headers:{...headers(),'X-Warp-Session':token},body:JSON.stringify(body)})
   const data=await res.json()
   if(!res.ok)throw Error(data.error?.message||'Control request failed')
   return data
 }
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
 function button(text,fn){
   const node=el('button',text);node.onclick=fn;return node
 }
 const currentRef=()=>({id:selected,revision:project?.revision})
 const hidePanel=()=>{$('inspector').hidden=true}
 function switchMode(work){
   if(work&&busy)return toast('Stop chat generation before opening Work')
   closeStudio()
   mode=work
   document.body.classList.toggle('working',work)
   $('chatMode').setAttribute('aria-pressed',String(!work))
   $('workMode').setAttribute('aria-pressed',String(work))
   sessionStorage.warpMode=work?'work':'chat'
   if(mobile())document.body.classList.add('hide')
   wave()
   if(work)refresh()
   else {resize();checkDraft();update()}
 }
 $('workMode').onclick=()=>switchMode(true)
 $('chatMode').onclick=()=>switchMode(false)
 document.addEventListener('keydown',e=>{
    if(!mode||document.querySelector('dialog[open]'))return
    if(e.ctrlKey&&e.key==='u'){e.preventDefault();e.stopImmediatePropagation();if(project&&!running())mutate('fork')}
    if(e.key==='Escape'&&!$('inspector').hidden){e.stopImmediatePropagation();hidePanel()}
 },true)
 function saveOptions(){
   if(selected)localStorage.setItem('warpOptions-'+selected,JSON.stringify(config))
   controls()
 }
 function controls(){
   $('workKind').value=config.mode
   $('workCost').textContent=config.steps+' calls · '+config.budget+' thinking'
   const pending=project?.changes?.length||0
   const live=running()&&active===selected
   $('workSend').textContent=live?'Stop':config.mode==='plan'?'Plan':'Build'
   $('workSend').classList.toggle('stop',live)
   $('workSend').disabled=waiting||(!live&&(running()||!project||!!project.invalid||status!=='ready'||!$('workPrompt').value.trim()))
   for(const id of ['sessionMenu','workKind','taskSettings','pickProject','playground','pickStart','emptyStart','applyChanges','discardChanges'])$(id).disabled=running()||waiting
   $('workHint').textContent=live?'Pi is working in the review copy. You can leave this tab.':
     running()?'Another session is active. Select it in the sidebar.':
     status!=='ready'?'Model '+status+' · Open Engine to inspect the worker.':
     config.mode==='plan'?'Read-only · Pi can inspect the review copy without editing.':
     'Review before apply · '+(config.allowed.length?'Edits limited to '+config.allowed.length+' paths':'Supported text files')+' · No shell'
   $('reviewNotice').hidden=(!pending&&!project?.invalid)||running()
   if(!$('reviewNotice').hidden)$('reviewNotice').replaceChildren(button(project.invalid||('Review '+pending+' changed file'+(pending===1?'':'s')+'  →'),()=>showPanel('changes')))
   $('applyChanges').disabled=waiting||running()||!pending||!!project?.invalid||!!project?.failures?.length||project?.changes.some(c=>c.check==='error')
   $('inspectFiles').textContent=pending?'Changes · '+pending:'Files'
   $('workPrompt').disabled=waiting
   $('chatMode').title=running()?'Chat shares the worker with Pi':'Open chat'
 }
 function renderTurns(){
   const feed=$('workFeed'),container=$('workTurns')
   const pin=feed.scrollHeight-feed.scrollTop-feed.clientHeight<65
   const opened=new Set([...container.querySelectorAll('details[open]')].map(x=>x.dataset.key))
   container.replaceChildren()
   if(!project.turns.length){
     const welcome=el('div',undefined,'welcomeWork')
     welcome.append(el('h2','What should Pi work on?'),el('p','Plan reads your project. Build stages edits here for review. You can keep working on a draft before applying it.'))
     for(const [k,text] of [['plan','Map the project and explain its entry points'],['plan','Review the code for bugs and missing tests'],['build','Build a self-contained HTML prototype']]){
        welcome.append(button(text,()=>{config.mode=k;$('workPrompt').value=text+'. ';saveOptions();$('workPrompt').focus()}))
     }
     container.append(welcome)
   }
   for(const [i,t] of project.turns.entries()){
      const article=el('article'),live=t.state==='running',head=el('div','Pi · '+(t.settings.mode==='plan'?'Plan':'Build'),'byline'+(live?' live':''))
      head.append(el('small',t.state+' · '+(live?Math.max(0,Math.floor(Date.now()/1000-t.started)):t.seconds)+'s · '+t.tools+'/'+t.settings.steps+' calls'+(t.attempt>1?' · repair':'')))
      article.append(el('div',t.prompt,'user'),head)
      if(t.events.length){
        const d=el('details')
        d.dataset.key=String(i)
        d.open=opened.has(String(i))||live
        d.append(el('summary','Activity · '+t.events.length),el('pre',t.events.join('\n')))
        article.append(d)
      }
      if(t.answer||live){
        const result=el('div',undefined,'result')
        const parts=(t.answer.trim()||'Waiting for the local model…').split(/(`[^`\n]+`)/g)
        for(const [j,s] of parts.entries())result.append(j%2?el('code',s.slice(1,-1)):document.createTextNode(s))
        article.append(result)
      }
      if(t.error)article.append(el('p',t.error,'workError'))
      if(!live){
        article.append(button('Reuse prompt',()=>{$('workPrompt').value=t.prompt;$('workPrompt').focus();controls()}))
        if(t.answer)article.append(button('Copy',()=>navigator.clipboard.writeText(t.answer).then(()=>toast('Answer copied'))))
      }
      container.append(article)
   }
   if(pin||lastRevision<0)feed.scrollTop=feed.scrollHeight
   feed.querySelectorAll('.byline.live + details pre').forEach(n=>n.scrollTop=n.scrollHeight)
 }
 function show(data){
   if(data.cancelled)return
   const previous=selected,was=active
   active=data.active
   if(was&&!active)health().then(controls)
   project=data.project
   selected=project?.id||''
   localStorage.warpProject=selected
   if(previous!==selected||lastRevision<0){
      lastRevision=-1
      config=defaults()
      try{Object.assign(config,JSON.parse(localStorage.getItem('warpOptions-'+selected)||'{}'))}catch{}
      $('workPrompt').value=sessionStorage.getItem('warpDraft-'+selected)||''
      hidePanel()
   }
   $('piVersion').textContent=data.pi?'Pi '+data.pi:'Pi missing · Check installation'
   $('sessionList').replaceChildren()
   for(const s of data.projects.slice().reverse()){
      const b=button('',()=>{if(waiting)return;selected=s.id;lastRevision=-1;refresh();if(mobile())document.body.classList.add('hide')})
      b.append(el('b',s.name),el('small',s.id===active?'● Working':(s.pending?s.pending+' pending · ':'')+s.id.slice(0,6)))
      b.title=s.root
      b.classList.toggle('chosen',s.id===selected)
      $('sessionList').append(b)
   }
   $('landing').hidden=!!project
   $('workSession').hidden=!project
   if(project){
      $('projectName').textContent=project.name
      $('projectRoot').textContent=project.root
      $('projectRoot').title=project.root
      if(lastRevision!==project.revision||active||was){
        renderTurns()
        if(!active&&was&&project.changes.length&&!mobile())showPanel('changes')
        else if(!$('inspector').hidden&&lastRevision!==project.revision)showPanel(tab)
        lastRevision=project.revision
      }
   }
   controls()
   clearTimeout(refreshTimer)
   if(active)refreshTimer=setTimeout(refresh,850)
 }
 async function refresh(){
   if(waiting)return
   const stamp=++requestID
   try{
     let data=await ask('state',{id:selected})
     if(!data.project&&data.projects.length)data=await ask('state',{id:data.projects.at(-1).id})
     if(stamp===requestID)show(data)
   }catch(e){failure(e);if(active)refreshTimer=setTimeout(refresh,2000)}
 }
 async function mutate(action,extra={}){
   if(waiting)return
   ++requestID;waiting=true;controls()
   if(action==='pick')toast('Choose a folder in the Windows dialog')
   try{
     const data=await ask(action,{...currentRef(),...extra})
     if(action==='run'){
       $('workPrompt').value='';sessionStorage.removeItem('warpDraft-'+selected)
       hidePanel()
     }
     if(action==='stop'){toast('Stopping Pi…');return}
     if(['undo','apply','discard','refresh'].includes(action))hidePanel()
     if(['discard','undo'].includes(action))lastRevision=-1
     show(data)
     if(action==='run')$('workFeed').scrollTop=$('workFeed').scrollHeight
     if(['pick','fork','playground'].includes(action)&&mobile())document.body.classList.add('hide')
     if(action==='apply')toast('Applied to disk · Undo in session actions')
     if(action==='undo')toast('Restored the previous files')
   }catch(e){failure(e);if(action==='apply'||action==='undo')setTimeout(refresh,200)}
   finally{
      waiting=false;controls()
      clearTimeout(refreshTimer)
      if(active)refreshTimer=setTimeout(refresh,600)
   }
 }
 $('pickProject').onclick=$('pickStart').onclick=()=>mutate('pick')
 $('playground').onclick=$('emptyStart').onclick=()=>mutate('playground')
 $('workKind').onchange=e=>{config.mode=e.target.value;saveOptions()}
 $('workPrompt').oninput=()=>{sessionStorage.setItem('warpDraft-'+selected,$('workPrompt').value);controls()}
 $('workPrompt').onkeydown=e=>{
   if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&!running()){e.preventDefault();$('workSend').click()}
 }
 $('workSend').onclick=()=>running()?mutate('stop'):mutate('run',{...config,prompt:$('workPrompt').value})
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
 $('taskSettings').onclick=()=>{
    for(const key of ['Budget','Tokens','Minutes','Steps'])$('pi'+key).value=config[key.toLowerCase()]
    $('piRepair').checked=config.repair
    $('piAllowed').value=config.allowed.join('\n')
    $('piRules').replaceChildren()
    config.requirements.forEach(addRule)
    $('piOptions').showModal()
 }
 $('piForm').onsubmit=e=>{
    e.preventDefault()
    config.requirements=[...$('piRules').children].map(row=>({path:row.children[0].value.trim().replaceAll('\\','/'),text:row.children[1].value}))
    Object.assign(config,{budget:$('piBudget').value,tokens:+$('piTokens').value,steps:+$('piSteps').value,minutes:+$('piMinutes').value,repair:$('piRepair').checked,allowed:$('piAllowed').value.split('\n').map(s=>s.trim().replaceAll('\\','/')).filter(Boolean)})
    saveOptions();$('piOptions').close()
 }
 document.querySelectorAll('[data-dismiss]').forEach(b=>b.onclick=()=>b.closest('dialog').close())
 $('sessionMenu').onclick=()=>{
   $('activeFolder').textContent=project.root+' · '+project.id.slice(0,6)
   $('refreshProject').disabled=!!project.changes.length
   $('undoApply').disabled=!project.undo||!!project.changes.length
   $('forgetProject').disabled=!!project.changes.length
   $('sessionActions').showModal()
 }
 for(const [id,action,message] of [
   ['forkSession','fork'],['refreshProject','refresh'],
   ['undoApply','undo','Restore the last applied files, remove files created by that apply and reset this Pi conversation?'],
   ['forgetProject','forget','Delete this local session, review copy and undo history? Project files stay on disk.'],
   ['discardChanges','discard','Discard the pending edits and reset this session’s Pi conversation?']
 ])$(id).onclick=()=>{
    if(message&&!confirm(message))return
    $('sessionActions').close();mutate(action)
 }
 $('exportWork').onclick=()=>download('pi-session.json',JSON.stringify({name:project.name,turns:project.turns},null,2))
 $('renameSession').onclick=()=>{
    const name=window.prompt('Name this work session',project.name)
    if(name?.trim()){$('sessionActions').close();mutate('rename',{name})}
 }
 $('applyChanges').onclick=()=>{
    if(confirm('Apply all '+project.changes.length+' reviewed changes to '+project.root+'?\n\n'+project.changes.map(x=>x.path).join('\n')))mutate('apply')
 }
 function fileRows(){
   const q=$('fileQuery').value.toLowerCase()
   const changes=new Map(project.changes.map(x=>[x.path,x]))
   const names=(tab==='changes'?[...changes.keys()]:Array.from(new Set([...project.files,...changes.keys()]))).filter(k=>k.toLowerCase().includes(q))
   $('fileCount').textContent=names.length+' shown · '+project.skipped+' entries excluded'
   $('fileCount').title='UTF-8 text up to 512 KiB. Hidden, linked, build and common secret paths are excluded.'
   $('fileItems').replaceChildren()
   for(const k of names){
      const c=changes.get(k)
      const b=button((c?c.check==='error'?'! ':c.new?'+ ':'~ ':'')+k,()=>openFile(k))
      b.title=c?c.detail:k;b.classList.toggle('selected',preview?.path===k)
      $('fileItems').append(b)
   }
 }
 function showPanel(which){
   tab=which;preview=null
   $('filePreview').hidden=true
   $('inspector').hidden=false
   $('fileList').classList.toggle('selected',tab==='files')
   $('changeList').classList.toggle('selected',tab==='changes')
   $('changeList').textContent='Changes · '+project.changes.length
   $('reviewActions').hidden=tab!=='changes'||(!project.changes.length&&!project.invalid)
   const count=k=>project.changes.filter(c=>c.check===k).length
   const rules=project.requirements?.length
   $('checks').textContent=project.invalid||project.failures?.join('\n')||('Syntax · '+count('pass')+' passed · '+count('unchecked')+' unchecked. '+(rules?rules+' text check'+(rules===1?'':'s')+' passed. ':'')+'Tests not run.')
   $('fileQuery').value=''
   fileRows()
   if(tab==='changes'&&project.changes.length&&!running())openFile(project.changes[0].path)
 }
 $('inspectFiles').onclick=()=>showPanel(project.changes.length||project.invalid?'changes':'files')
 $('fileList').onclick=()=>showPanel('files')
 $('changeList').onclick=()=>showPanel('changes')
 $('closeInspector').onclick=hidePanel
 $('fileQuery').oninput=fileRows
 async function openFile(path){
   if(running())return toast('File preview resumes once Pi stops')
   const id=selected
   try{
      const data=await ask('view',{id,path})
      if(id!==selected)return
      preview={path,...data}
      preview.type=({md:'markdown',html:'html',svg:'svg',csv:'csv',tsv:'tsv',json:'json'})[path.split('.').at(-1).toLowerCase()]
      $('previewFile').hidden=!preview.type
      $('filePreview').hidden=false
      $('fileName').textContent=path
      $('fileName').title=path
      $('viewDiff').hidden=!data.diff
      $('viewDiff').click()
      fileRows()
   }catch(e){failure(e)}
 }
 function paint(diff){
   const node=$('fileText')
   node.replaceChildren()
   const check=project.changes.find(c=>c.path===preview.path)
   if(diff&&check)node.append(el('span',check.detail,check.check==='error'?'minus':''))
   if(!diff||!preview.diff)node.append(document.createTextNode(preview.text))
   else for(const s of preview.diff.split('\n'))node.append(el('span',s||' ',s.startsWith('+')?'plus':s.startsWith('-')?'minus':''))
   node.scrollTop=0
 }
 $('viewDiff').onclick=()=>paint(true)
 $('viewFile').onclick=()=>paint(false)
 $('previewFile').onclick=()=>{hidePanel();openStudio(preview.type,preview.text);$('filename').value=preview.path.split('/').at(-1)}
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
 let oldCtx=ctx
 setInterval(async()=>{
    $('engineOpen').querySelector('span').textContent=(ctx%1024===0?ctx/1024+'K':fmt(ctx))+' · Engine'
    if(oldCtx!==ctx){oldCtx=ctx;checkDraft()}
    if(mode)controls()
    if($('engineDialog').open&&!enginePending){
       try{
          const data=await ask('engine')
          if(engine?.changing&&!data.changing&&!data.error)checkDraft()
          engineInfo(data,engine?.changing&&!data.changing)
       }catch(e){failure(e)}
    }
 },1200)
 if(sessionStorage.warpMode==='work')switchMode(true)
})()
