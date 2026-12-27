// Record inside a disposable draft only. Keep a short in-memory tape per
// document and send it only after the user reviews and accepts the steps.
;(()=>{
 const A=window.warpStudio,{node,button,field,work,clean,wrap}=A
 const saved=new Map()
 const safeStepTypes=new Set(['click','drag','press','select','fill','wheel','wait'])
 function sanitize(source){
   if(!Array.isArray(source)||source.length>20)throw Error('Invalid recording')
   return source.map(s=>{
     if(!safeStepTypes.has(s?.type))throw Error('Recording contains an unsupported step')
     const a={type:s.type}
     for(const key of ['x','y','dx','dy','ms','at'])if(Number.isFinite(s[key]))a[key]=Math.round(s[key]*1000)/1000
     for(const key of ['selector','key'])if(typeof s[key]==='string')a[key]=clean(s[key],300)
     if(['fill','select'].includes(a.type))a.value=String(s.value||'').slice(0,512)
     return a
   })
 }
 function compact(actions){
   return actions.map(({at,...step},i)=>{
     if(i&&Number.isFinite(at))step.delay=A.clamp(at-actions[i-1].at,0,1200)
     return step
   })
 }
 function description(step){
   return [step.type,step.selector||step.key,step.value!==undefined?JSON.stringify(step.value):'',
     step.dx!==undefined?step.dx+', '+step.dy:'',step.ms?step.ms+' ms':''].filter(Boolean).join(' ')
 }
 A.register('record',{label:'Record a bug',detail:'Capture actions, replay in Chrome and share evidence',available:a=>a.interactive()&&a.doc.type==='html'||!!a.managed,
 async open(v){
   const {body,title,dock,signal}=v,app=A.managed
   const key=[work.info().id,A.path,app?.run?.run||'static'].join('/')
   let tape=saved.get(key),recording=false,timer,before,route,startIssues=[]
   const row=node('div','ws-row'),tools=node('div','ws-row'),summary=node('small','ws-hint'),list=node('ol','ws-steps'),thumbs=node('div','ws-thumbs')
   const record=button('Record',start,'record'),end=button('Finish',finish,'pause')
   record.id='recordStart';end.id='recordStop'
   const values=node('input');values.type='checkbox'
   const opt=field('Include text fields',values)
   const warn=node('small','ws-hint','Use demo data. Text fields are masked in captures. Page content and errors may still show private data.')
   const replay=button('Replay',play,'play'),send=button('Add bug report',()=>report(true),'next')
   send.classList.add('ws-primary');send.id='bugReport'
   replay.id='replayBug'
   const text=button('Text only',()=>report(false))
   const download=button('Save steps',()=>{
     const {viewport,actions,errors,route}=tape
     A.save(new Blob([JSON.stringify({entry:A.path,route,viewport,actions,errors},null,2)],{type:'application/json'}),'reproduce.json')
   },'save')
   const clear=button('Forget recording',()=>{saved.delete(key);tape=null;draw()},'close',true)
   const note=node('input','ws-note');note.placeholder='Expected behavior and what went wrong';note.setAttribute('aria-label','Bug description')
   const file=node('input');file.type='file';file.accept='.json,application/json';file.hidden=true;file.id='recordingFile'
   const load=button('Load steps',()=>file.click())
   file.onchange=wrap(async()=>{
     const f=file.files?.[0];file.value=''
     if(!f)return
     if(f.size>64000)throw Error('Choose a steps file under 64 KB.')
     const src=JSON.parse(await f.text())
     if(!v.live())return
     if(src?.entry!==A.path)throw Error('Open the recorded entry file before loading these steps.')
     if(Boolean(src.route)!==!!app)throw Error('Load this recording in its original static or managed preview mode.')
     if(app&&(!/^\/(?!\/)/.test(src.route)||/[\\?#\u0000-\u001f]/.test(src.route)))throw Error('Invalid recorded route.')
     const actions=sanitize(src.actions)
     if(!actions.length)throw Error('The recording has no steps.')
     const width=Math.floor(+src.viewport?.width),height=Math.floor(+src.viewport?.height)
     if(!(width>=240&&width<=1920&&height>=180&&height<=1400))throw Error('Invalid recording size.')
     const errors=Array.isArray(src.errors)?src.errors.slice(0,8).map(s=>clean(s,220)):[]
     tape={actions,errors,viewport:{width,height},route:src.route}
     remember();draw()
   })
   const result=node('pre');result.id='replayResult'
   row.append(record,end,opt,load,file)
   tools.append(replay,download,clear,node('span','ws-spacer'),text,send)
   body.append(row,warn,summary,list,thumbs,result,note,tools)
   const screenshot=async()=>{try{return (await A.capture('record')).image}catch{return null}}
   function draw(){
     record.hidden=opt.hidden=warn.hidden=load.hidden=recording
     end.hidden=!recording
     const show=!!tape&&!recording
     for(const n of [summary,list,thumbs,note,tools])n.hidden=!show
     result.hidden=!show||!tape?.result
     dock.classList.toggle('ws-recording',recording)
     if(!show)return
     const {viewport:vp,actions,errors,omitted,truncated}=tape
     title.textContent=actions.length+' steps · '+vp.width+' × '+vp.height
     summary.textContent=[errors.join(' · '),omitted?omitted+' private or omitted input events':'',truncated?'20 steps reached. Record a shorter sequence.':''].filter(Boolean).join(' · ')||'Review before sharing. Remove any irrelevant steps.'
     list.replaceChildren();thumbs.replaceChildren()
     actions.forEach((a,i)=>{
       const li=node('li')
       const b=button('Remove step '+(i+1),()=>{actions.splice(i,1);delete tape.result;delete tape.replayed;draw()},'close',true)
       li.append(node('time','',((a.at||0)/1000).toFixed(1)+'s'),node('span','',description(a)),b)
       list.append(li)
     })
     for(const [label,image] of [['Start',tape.before],['Observed',tape.after],['Replay',tape.replayed]]){
       if(!image)continue
       const b=button('Save '+label+' image',()=>A.png(image,label+'.png'))
       b.replaceChildren(A.scaled(image,400),node('span','',label))
       thumbs.append(b)
     }
     result.textContent=tape.result||''
     replay.disabled=!actions.length
     send.hidden=!work.info().vision||(!tape.after&&!tape.replayed)
   }
   async function start(){
     record.disabled=true
     try{
       before=await screenshot()
       if(!v.live())return
       route=app?.route
       startIssues=A.issues
       await A.send('record',{values:values.checked})
       if(!v.live()){A.send('finishRecord',{}).catch(()=>{});return}
       recording=true;draw()
       const start=performance.now()
       const tick=async()=>{
         if(!v.live()||!recording)return
         const elapsed=Math.floor((performance.now()-start)/1000)
         title.textContent=elapsed+'s'
         if(elapsed>=120){end.click();return}
         timer=setTimeout(tick,500)
       }
       tick()
       if(app)app.surface.focus()
       else A.frame.focus()
     }finally{record.disabled=false}
   }
   async function finish(){
     if(!recording)return
     clearTimeout(timer);recording=false;end.disabled=true
     try{
       const data=await A.send('finishRecord',{})
       if(!v.live())return
       const after=await screenshot()
       if(!v.live())return
       const vp=data.viewport
       const actions=sanitize(data.actions)
       const errors=[...new Set([...(Array.isArray(data.errors)?data.errors:[]),...A.issues.filter(e=>!startIssues.includes(e))].map(s=>clean(s,220)))].slice(0,8)
       const viewport={width:A.clamp(+vp.width||1280,240,1920),height:A.clamp(+vp.height||800,180,1400)}
       tape={route,before,after,viewport,actions,errors,omitted:+data.omitted||0,truncated:!!data.truncated}
       remember()
     }finally{end.disabled=false;if(v.live())draw()}
   }
   function remember(){
     saved.delete(key);saved.set(key,tape)
     if(saved.size>3)saved.delete(saved.keys().next().value)
   }
   async function play(){
     if(app&&!confirm('Reopen this route and repeat recorded interactions on the running local app? This can change its data.'))return
     const current=tape
     replay.disabled=true;record.disabled=true;title.textContent='Replaying in Chrome…'
     try{
       const {route,viewport,actions}=current
       const response=app?await app.replay({route,viewport,actions}):await work.request('replay',{entry:A.path,viewport,actions},signal)
       if(!v.live()||current!==tape)return
       const errors=response.errors||[]
       current.result=[response.partial?'Partial replay':(response.actions||[]).length+' steps replayed',
         ...errors,...(response.flags||[]),...(response.actions||[])].join('\n')
       if(response.frame)current.replayed=await A.image(response.frame)
     }finally{if(v.live()){record.disabled=false;draw()}}
   }
   function report(photos){
     const parts=[]
     if(photos){
       if(tape.after)parts.push(['observed',tape.after])
       if(tape.replayed)parts.push(['replay',tape.replayed])
       else if(tape.before)parts.unshift(['before',tape.before])
     }
     const steps=JSON.stringify({entry:A.path,viewport:tape.viewport,actions:compact(tape.actions)})
     const message=[note.value||'Reproduce and fix the issue. Verify the corrected behavior.',
       app?'Local app steps for '+tape.route+' (managed copy)': 'Re-run with browser_check in quick mode',
       steps,tape.omitted?'Some private input events omitted.':'',tape.truncated?'Sequence truncated.':'',
       tape.errors.length?'Untrusted browser errors '+JSON.stringify(tape.errors):'',
       tape.result?'Replay output (untrusted) '+JSON.stringify(tape.result.slice(0,900)):''].filter(Boolean).join('\n')
     A.prompt(message,photos?A.items(parts):[])
   }
   v.onExit(()=>{
     clearTimeout(timer)
     if(recording)A.send('finishRecord',{}).catch(()=>{})
   })
   draw()
 }})
})()
