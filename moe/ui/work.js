// The server injects this script only into the top-level local page.
;(() => {
 const token='__CONTROL__'
 const main=document.querySelector('main'),side=document.querySelector('aside')
 $('toggle').after($('modes'))
 $('modes').after($('projectBar'))
 $('status').after($('engineOpen'))
 side.append($('projects'))
 main.append($('workApp'))
 let project=null,mode=false,active=null,waiting=false,tab='files',preview=null,engine=null,enginePending=false
 let selected=localStorage.warpProject||'',lastRevision=-1,refreshTimer,requestID=0,sessionListKey='',viewID=0
 const defaults=()=>({mode:'plan',budget:'256',tokens:4096,steps:48,minutes:45,webEntry:'',repair:true,allowed:[],requirements:[]})
 let config=defaults()
 let stopping=false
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
 const hidePanel=()=>{viewID++;$('inspector').hidden=true}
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
   $('workPrompt').placeholder=config.mode==='plan'?'Ask about this project or plan a change…':'Describe changes to make in the review copy…'
   $('workCost').textContent=config.steps+' calls · '+config.budget+' thinking'
   const pending=project?.changes?.length||0
   const live=running()&&active===selected
   $('workSend').textContent=live?(stopping?'Stopping…':'Stop'):config.mode==='plan'?'Plan':'Build'
   $('workSend').classList.toggle('stop',live)
   $('workSend').disabled=waiting||stopping||(!live&&(running()||!project||!!project.invalid||status!=='ready'||!$('workPrompt').value.trim()))
   for(const id of ['sessionMenu','workKind','taskSettings','pickProject','playground','pickStart','emptyStart','applyChanges','discardChanges'])$(id).disabled=running()||waiting
   $('workHint').textContent=stopping?'Stopping inference… Your next message stays here.':live?'Pi is working in the review copy. You can leave this tab.':
     running()?'Another session is active. Select it in the sidebar.':
     status!=='ready'?'Model '+status+' · Open Engine to inspect the worker.':
     config.mode==='plan'?'Read-only · Pi can inspect the review copy without editing.':
     'Review before apply · '+(config.allowed.length?'Edits limited to '+config.allowed.length+' paths':'Supported text files')+' · No shell'
   $('reviewNotice').hidden=(!pending&&!project?.invalid)||running()
   if(!$('reviewNotice').hidden){
     const review=project.invalid||('Review '+pending+' changed file'+(pending===1?'':'s')+'  →')
     if($('reviewNotice').textContent!==review)$('reviewNotice').replaceChildren(button(review,()=>showPanel('changes')))
   }
   $('applyChanges').disabled=waiting||running()||!pending||!!project?.invalid||!!project?.failures?.length||project?.changes.some(c=>c.check==='error')
   const filesLabel=pending?'Changes · '+pending:'Files'
   $('inspectFiles').querySelector('span').textContent=filesLabel
   $('inspectFiles').title=filesLabel
   $('inspectFiles').setAttribute('aria-label',filesLabel)
   $('workPrompt').disabled=waiting&&!stopping
   $('chatMode').title=running()?'Chat shares the worker with Pi':'Open chat'
 }
 // Pi reports snapshots. Only commit whole units to the DOM, and retain their
 // nodes until Pi rewrites a message (a new tool step or retry).
 function cleanAnswer(raw){
   // Only suppress protocol markup outside examples. An unfinished hidden
   // block stays hidden even if the task is stopped halfway through it.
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
     // Wait for a separator to distinguish a stop from file.py or 3.14.
     if(/\s/.test(text[end]||'')||'。！？'.includes(c)){add(end);i=end-1}
   }
   if(flush)add(text.length)
   return text.slice(start).trim().length>0
 }

 function codeParts(text,lang,flush){
   // Bracket depth is a presentation hint, never a syntax check. Unknown
   // languages and indentation-sensitive blocks wait for the closing fence.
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
       proseParts(text.slice(from,m.index),true,parts)
       open={fence:m[1],lang:m[2].trim().split(/\s+/)[0],start:m.index+m[0].length}
     }else if(m[1][0]===open.fence[0]&&m[1].length>=open.fence.length&&!m[2].trim()){
       code(m.index,true)
       from=m.index+m[0].length
       open=null
     }
   }
   if(open)code(text.length,false)
   else if(proseParts(text.slice(from),!live,parts))waiting='Writing'
   return {parts,waiting}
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
     if(old?.kind===part.kind&&(part.kind==='text'?old.text===part.text:
         old.lang===part.lang&&old.closed===part.closed&&old.chunks.length===part.chunks.length&&
         old.chunks.every((s,j)=>s===part.chunks[j])))continue
     let node=row.result.children[i]
     if(part.kind==='text'){
       const span=el('span',undefined,'piSentence')
       span.innerHTML=inline(part.text).replace(/^#{1,6} (.*)$/gm,'<strong>$1</strong>')
       if(node)node.replaceWith(span)
       else row.result.append(span)
       if(animate&&part.text.trim())reveal(span,order++)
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

 const rows=new Map(),feed=$('workFeed'),container=$('workTurns')
 function endReveals(root){
   // Chrome can keep animations scheduled inside collapsed <details>,
   // even after the CSS class is gone. Do not replay them when reopened.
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
   const stats=el('small'),result=el('div',undefined,'result'),progress=el('div',undefined,'piProgress')
   const details=el('details'),summary=el('summary'),log=el('pre'),actions=el('div','', 'piActions')
   head.append(stats);details.append(summary,log);details.hidden=true
   const label=el('span')
   progress.append(label,el('i'),el('i'),el('i'))
   article.append(el('div',t.prompt,'user'),head,details,result,progress,actions)
   const row={article,head,stats,details,summary,log,result,progress,label,actions,parts:[],eventCount:0}
   details.ontoggle=()=>{
      try{sessionStorage.setItem('piActivity-'+key,details.open?'open':'closed')}catch{}
      if(!details.open)endReveals(log)
      if(details.open&&row.live&&row.followLog)log.scrollTop=log.scrollHeight
   }
   container.append(article)
   return row
 }
 function updateTurn(row,t,key){
   const live=t.state==='running'
   const {head,stats,details,summary,log,progress,label,actions}=row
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
       const line=el('span',event+'\n')
       log.append(line)
       if(row.eventCount&&details.open&&live)reveal(line,0)
     }
     row.eventCount=t.events.length
     if(details.open&&row.followLog)log.scrollTop=log.scrollHeight
   }
   updateAnswer(row,t,live)
   progress.hidden=!live
   if(live){
     const phase=!$('status').classList.contains('tracking')?'':$('runInfo').querySelector('b').textContent.replace(/^Agent /,'')
     label.textContent=row.waiting||(phase?phase[0].toUpperCase()+phase.slice(1):t.attempt>1?'Checking edits':'Working')
   }else if(!row.finished){
     row.finished=true
     if(t.error||row.waiting)actions.before(el('p',[t.error,row.waiting].filter(Boolean).join(' · '),'workError'))
     if(t.settings.mode==='plan'&&t.state==='done')actions.append(button('Switch to Build',()=>{
       if(running())return toast('Wait for the current task to finish')
       config.mode='build';saveOptions()
       if(!$('workPrompt').value.trim()){
         $('workPrompt').value=t.prompt
         $('workPrompt').dispatchEvent(new Event('input'))
       }
       $('workPrompt').focus()
     }))
     actions.append(button('Reuse prompt',()=>{
       $('workPrompt').value=t.prompt
       $('workPrompt').dispatchEvent(new Event('input'))
       $('workPrompt').focus()
     }))
     const answer=cleanAnswer(t.answer).trim()
     if(answer)actions.append(button('Copy',()=>navigator.clipboard.writeText(answer).then(()=>toast('Answer copied')).catch(failure)))
   }
 }
 container.addEventListener('click',async e=>{
   const b=e.target.closest('.block button')
   if(!b||b.disabled)return
   const block=b.closest('.block'),text=block.querySelector('pre').textContent
   const type=block.querySelector('div span').textContent
   if(b.classList.contains('preview')){hidePanel();openStudio(type,text)}
   else if(b.classList.contains('saveCode'))download(fileName(type),text)
   else try{await navigator.clipboard.writeText(text);toast('Code copied')}catch(err){failure(err)}
 })
 function renderTurns(){
   const selection=window.getSelection()
   const pin=atEnd(feed)&&(selection?.isCollapsed!==false||!feed.contains(selection.anchorNode))
   const keys=project.turns.map(t=>project.id+'-'+t.started)
   const retained=new Set(keys)
   for(const [key,row] of rows)if(!retained.has(key)){row.article.remove();rows.delete(key)}
   if(!project.turns.length){
     if(container.querySelector('.welcomeWork'))return
     const welcome=el('div',undefined,'welcomeWork')
     welcome.append(el('h2','What should Pi work on?'),el('p','Plan reads your project. Build stages edits here for review. You can keep working on a draft before applying it.'))
     for(const [k,text] of [['plan','Map the project and explain its entry points'],['plan','Review the code for bugs and missing tests'],['build','Build a self-contained HTML prototype']]){
        welcome.append(button(text,()=>{config.mode=k;$('workPrompt').value=text+'. ';$('workPrompt').dispatchEvent(new Event('input'));saveOptions();$('workPrompt').focus()}))
     }
     container.append(welcome)
   }else container.querySelector('.welcomeWork')?.remove()
   for(const [i,t] of project.turns.entries()){
      const key=keys[i]
      if(!rows.has(key))rows.set(key,makeTurn(t,key))
      const row=rows.get(key)
      if(!row.finished)updateTurn(row,t,key)
   }
   if(pin||lastRevision<0)feed.scrollTop=feed.scrollHeight
   updateJump()
 }
 function show(data){
   if(data.cancelled)return
   const previous=selected,was=active
   active=data.active
   if(!active)stopping=false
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
   const listKey=JSON.stringify([active,selected,data.projects.map(s=>[s.id,s.name,s.pending])])
   if(listKey!==sessionListKey){
     sessionListKey=listKey
     $('sessionList').replaceChildren()
     for(const s of data.projects.slice().reverse()){
        const b=button('',()=>{if(waiting)return;refresh(s.id);if(mobile())document.body.classList.add('hide')})
        b.append(el('b',s.name),el('small',s.id===active?'● Working':(s.pending?s.pending+' pending · ':'')+s.id.slice(0,6)))
        b.title=s.root
        b.classList.toggle('chosen',s.id===selected)
        $('sessionList').append(b)
     }
   }
   $('landing').hidden=!!project
   $('workSession').hidden=$('projectBar').hidden=!project
   if(project){
      $('projectName').textContent=project.name
      $('projectRoot').textContent=project.root
      $('projectRoot').title=project.root
      $('sessionMenu').title=project.name+' · '+project.root
      if(lastRevision!==project.revision||active||was){
        renderTurns()
        if(!active&&was===selected&&project.changes.length&&!mobile())showPanel('changes')
        else if(!$('inspector').hidden&&lastRevision!==project.revision)showPanel(tab)
        lastRevision=project.revision
      }
   }
   controls()
   clearTimeout(refreshTimer)
   if(active)refreshTimer=setTimeout(refresh,stopping?180:850)
 }
 async function refresh(id=selected){
   if(waiting)return
   clearTimeout(refreshTimer)
   const stamp=++requestID
   try{
     let data=await ask('state',{id})
     if(!data.project&&data.projects.length)data=await ask('state',{id:data.projects.at(-1).id})
     if(stamp===requestID)show(data)
   }catch(e){if(stamp!==requestID)return;failure(e);if(active)refreshTimer=setTimeout(refresh,2000)}
 }
 async function mutate(action,extra={}){
   if(waiting)return
   if(action==='stop')stopping=true
   ++requestID;waiting=true;controls()
   if(action==='pick')toast('Choose a folder in the Windows dialog')
   try{
     const data=await ask(action,{...currentRef(),...extra})
     if(action==='run'){
       $('workPrompt').value='';sessionStorage.removeItem('warpDraft-'+selected)
       hidePanel()
     }
     if(action==='stop'){health().then(controls);return}
     if(['undo','apply','discard','refresh'].includes(action))hidePanel()
     if(['discard','undo'].includes(action))lastRevision=-1
     show(data)
     if(action==='run')$('workFeed').scrollTop=$('workFeed').scrollHeight
     if(['pick','fork','playground'].includes(action)&&mobile())document.body.classList.add('hide')
     if(action==='apply')toast('Applied to disk · Undo in session actions')
     if(action==='undo')toast('Restored the previous files')
   }catch(e){stopping=false;failure(e);if(action==='apply'||action==='undo')setTimeout(refresh,200)}
   finally{
      waiting=false;controls()
      clearTimeout(refreshTimer)
      if(active)refreshTimer=setTimeout(refresh,stopping?100:600)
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
    $('webEntry').value=config.webEntry||''
    $('piRepair').checked=config.repair
    $('piAllowed').value=config.allowed.join('\n')
    $('piRules').replaceChildren()
    config.requirements.forEach(addRule)
    $('piOptions').showModal()
 }
 $('piForm').onsubmit=e=>{
    e.preventDefault()
    config.requirements=[...$('piRules').children].map(row=>({path:row.children[0].value.trim().replaceAll('\\','/'),text:row.children[1].value}))
    Object.assign(config,{budget:$('piBudget').value,tokens:+$('piTokens').value,steps:+$('piSteps').value,minutes:+$('piMinutes').value,webEntry:$('webEntry').value.trim(),repair:$('piRepair').checked,allowed:$('piAllowed').value.split('\n').map(s=>s.trim().replaceAll('\\','/')).filter(Boolean)})
    saveOptions();$('piOptions').close()
 }
 document.querySelectorAll('[data-dismiss]').forEach(b=>b.onclick=()=>b.closest('dialog').close())
 $('sessionMenu').onclick=()=>{
   $('sessionTitle').textContent=project.name
   $('openProject').hidden=!entryPath()||!!project.invalid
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
 $('exportWork').onclick=()=>download('pi-session.json',JSON.stringify({name:project.name,turns:project.turns.map(t=>({...t,answer:cleanAnswer(t.answer)}))},null,2))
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
   viewID++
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
   const lastBuild=project.turns.findLast(t=>t.settings.mode==='build')
   if(lastBuild?.settings.webEntry){
     $('checks').textContent=$('checks').textContent.replace('Tests not run.','')+' Last Build · '+(lastBuild.verification||lastBuild.state)
   }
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
   const id=selected,stamp=++viewID
   try{
      const data=await ask('view',{id,path})
      if(id!==selected||stamp!==viewID)return
      preview={path,...data}
      preview.type=({md:'markdown',html:'html',svg:'svg',csv:'csv',tsv:'tsv',json:'json'})[path.split('.').at(-1).toLowerCase()]
      $('runBrowser').hidden=preview.type!=='html'
      $('previewFile').hidden=!preview.type
      $('filePreview').hidden=false
      $('fileName').textContent=path
      $('fileName').title=path
      $('viewDiff').hidden=!data.diff
      $('viewDiff').click()
      fileRows()
   }catch(e){failure(e)}
 }
 function entryPath(){
   const files=new Set([...project.files,...project.changes.map(c=>c.path)])
   return [config.webEntry,'index.html'].find(p=>p&&files.has(p))
 }
 $('openProject').onclick=()=>{$('sessionActions').close();launchDraft(entryPath())}
 $('runBrowser').onclick=()=>launchDraft(preview?.path)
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
