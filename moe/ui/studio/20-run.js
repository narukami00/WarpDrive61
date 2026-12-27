// Managed apps run in a separate working copy and browser profile. Only
// frames, bounded input and inspection commands travel over the control API.
;(()=>{
 const A=window.warpStudio,{work,node,button,select,field,stage,studio,wrap,alertError}=A
 const approvedMessage='Only run projects you trust. This runs code as your Windows user. It can access your computer and network. Files start in a disposable copy. Changes there do not apply to the project.'
 const bar=node('div','ws-runbar ws-row');bar.hidden=true
 $('stage').before(bar)
 const launch=button('Run',()=>A.enter('run'),'play')
 launch.id='appLauncher';launch.hidden=true
 launch.title='Review this app’s launch command or open a terminal'
 $('studioTools').before(launch)
 A.on(name=>{
   if(name!=='document')return
   const files=work.info().files,doc=A.doc
   const pkg=files.some(f=>/(^|\/)package\.json$/i.test(f))
   const app=!!doc&&(pkg||files.some(f=>/(^|\/)(app|main|server)\.(py|c?js|mjs)$/.test(f))||
     /\.(vue|svelte|jsx|tsx|py)$/.test(A.path||''))
   launch.hidden=!app
   if(app&&doc.type==='html'&&pkg){
     $('studioNote').textContent='Static files · Use Run for a framework or development server.'
   }
 })
 let terminalLib=null
 function loadTerminal(){
   if(window.StudioTerminal)return Promise.resolve(window.StudioTerminal)
   if(!terminalLib)terminalLib=new Promise((ok,fail)=>{
     const script=node('script')
     script.src='/studio-assets/terminal.js'
     script.onload=()=>ok(window.StudioTerminal)
     script.onerror=()=>{terminalLib=null;fail(Error('Terminal renderer unavailable.'))}
     document.head.append(script)
   })
   return terminalLib
 }
 function runRequest(run,action,data={}){
   return work.request(action,{...data,run:run.run})
 }
 function mount(run){
   A.exit()
   A.managed?.detach()
   const session=work.info().id
   const img=node('img','studio-layer ws-remote'),path=node('input','ws-note')
   img.id='managedView';img.alt='Managed app preview';img.tabIndex=0;img.draggable=false
   img.setAttribute('aria-label','Managed app preview. Escape returns to the route field.')
   path.id='appRoute';path.value='/';path.setAttribute('aria-label','Local app route')
   let timer,disposed=false,running=false,backlog=[],delay=130,destination='/',errors=new Set(),replaying=false,syncing=false
   let previousRevision=work.info().revision,lastSent=0,wasLive=$('followDraft').getAttribute('aria-pressed')==='true'
   A.suppressLive()
   const sizes=select('App viewport',[['','Fit'],['390x844','Phone'],['768x1024','Tablet'],['1440x900','Desktop']],()=>schedule())
   const badge=node('span','ws-badge',':'+run.port)
   const loading=node('div','studio-layer ws-app-wait','Opening local app…')
   loading.setAttribute('role','status')
   const stop=button('Stop server',async()=>{
     stop.disabled=true
     try{detach(false);await runRequest(run,'stop');toast('Server stopped')}
     finally{stop.disabled=false}
   },'close',true)
   const go=button('Go to route',()=>{destination=path.value;schedule()},'next',true)
   const sync=button('Sync latest idle draft',()=>{
     if(!run.auto&&!confirm('Copy the latest draft into this running app and execute the updated code? This may restart its process.'))return
     return refresh()
   },'reset',true)
   const back=button('Back to file',()=>detach(),'undo',true)
   path.onkeydown=e=>{if(e.key==='Enter')go.click()}
   bar.replaceChildren(back,badge,path,go,sizes,sync,stop)
   bar.hidden=false;studio.classList.add('ws-managed')
   $('previewStatus').textContent='Managed app · Isolated Chrome'
   stage.append(img,loading)
   const request=(action,data={})=>{
     if(disposed||work.info().id!==session)throw A.abort()
     return runRequest(run,action,data)
   }
   async function refresh(){
     if(syncing)return
     syncing=sync.disabled=true
     try{
       const r=await request('sync',{confirm:true})
       if(disposed)return
       previousRevision=work.info().revision
       toast(r.changed?r.changed+' file(s) synced to the app':'App copy is up to date')
       if(r.replacement){
         run=app.run=r.replacement
         backlog=[];destination=path.value
         badge.textContent='Restarting…'
         for(let n=0;n<400&&!disposed;n++){
           await new Promise(r=>setTimeout(r,250))
           if(disposed)return
           const state=await request('status')
           if(!state.running)throw Error(state.error||'Server stopped. Check the output in Run & terminal.')
           if(state.ready){badge.textContent=':'+run.port;break}
         }
       }
     }finally{syncing=sync.disabled=false;schedule()}
   }
   function schedule(ms=0){
     if(!disposed&&!running){clearTimeout(timer);timer=setTimeout(render,ms)}
   }
   function push(e){
     if(disposed)return
     if(e.type==='move'&&backlog.at(-1)?.type==='move')backlog.pop()
     if(backlog.length<150)backlog.push(e)
     schedule()
   }
   function viewport(){
     if(sizes.value)return sizes.value.split('x').map(Number)
     return [Math.max(240,Math.min(1920,stage.clientWidth)),Math.max(180,Math.min(1400,stage.clientHeight))]
   }
   async function render(){
     if(running||disposed)return
     if(document.hidden||A.active?.id==='run'||replaying||syncing){schedule(550);return}
     running=true
     let wait=delay
     try{
       const state=work.info()
       if(run.auto&&state.revision!==previousRevision&&!state.busy&&!A.active){
         previousRevision=state.revision
         await refresh()
       }
       const [width,height]=viewport(),events=backlog.splice(0,60),route=destination
       destination=null
       const data=await request('viewer',{width,height,events,...(route!==null?{path:route}:{})})
       if(disposed||syncing)return
       img.src=data.frame;loading.hidden=true
       if(document.activeElement!==path)path.value=data.path
       app.label=run.kind+' '+data.path+' · '+data.width+' × '+data.height
       for(const text of data.errors||[])if(!errors.has(text)){errors.add(text);A.report(text)}
       if(backlog.length)wait=0
       else if(performance.now()-lastSent>10000)wait=450
     }catch(e){
       if(disposed||syncing)return
       wait=1800
       loading.hidden=false;loading.textContent=A.clean(e.message,160)+' · Check Run & terminal for logs.'
       if(!errors.has(e.message)){errors.add(e.message);A.report(e.message);alertError(e)}
       if(/stopped|not running|closed|changed or already/.test(e.message))detach()
     }finally{running=false;schedule(wait)}
   }
   function pointer(event,type){
     if(!img.naturalWidth)return
     const b=A.bounds(),x=(event.clientX-b.left)*b.w/b.width,y=(event.clientY-b.top)*b.h/b.height
     if(type!=='up'&&(x<0||x>=b.w||y<0||y>=b.h))return
     lastSent=performance.now()
     push({type,x,y,button:event.button,dx:event.deltaX,dy:event.deltaY})
   }
   img.onpointerdown=e=>{img.focus();img.setPointerCapture(e.pointerId);pointer(e,'down')}
   img.onpointermove=e=>pointer(e,'move')
   img.onpointercancel=img.onpointerup=e=>pointer(e,'up')
   img.onwheel=e=>{e.preventDefault();pointer(e,'wheel')}
   img.oncontextmenu=e=>e.preventDefault()
   const keys=new Set()
   img.onkeydown=img.onkeyup=e=>{
     if(e.key==='Escape'){if(e.type==='keydown')path.focus();return}
     if(e.metaKey||e.ctrlKey&&['l','r','w','t','v'].includes(e.key.toLowerCase()))return
     e.preventDefault();e.stopPropagation()
     if(e.type==='keydown')keys.add(e.key);else keys.delete(e.key)
     lastSent=performance.now()
     push({type:e.type==='keydown'?'keyDown':'keyUp',key:e.key})
   }
   img.onblur=()=>{for(const key of keys)push({type:'keyUp',key});keys.clear()}
   img.onpaste=e=>{e.preventDefault();push({type:'text',value:e.clipboardData.getData('text').slice(0,2048)})}
   function detach(notify=true){
     if(disposed)return
     if(notify)work.detachViewer(session,run.run).catch(()=>{})
     disposed=true;clearTimeout(timer);img.remove();loading.remove();bar.hidden=true;bar.replaceChildren()
     studio.classList.remove('ws-managed')
     $('previewStatus').textContent=$('studioNote').textContent
     A.managed=null
     if(wasLive&&A.doc&&!studio.hidden&&$('followDraft').getAttribute('aria-pressed')==='false'&&!$('followDraft').hidden)$('followDraft').click()
   }
   const app={
     run,surface:img,detach,label:run.kind,
     get route(){return path.value.split('?')[0]},
     async replay({route,viewport,actions}){
       replaying=true
       try{return await request('viewer',{path:route,...viewport,replay:actions})}
       finally{replaying=false}
     },
     send:async(command,args)=>(await request('viewer',{command,args})).value,
     async snapshot(redactFields=false){
       const {frame,width,height}=await request('viewer',{png:true,redactFields})
       const image=await A.image(frame)
       return {image:A.scaled(image,1920),w:width,h:height,kind:'Browser capture'}
     },
   }
   A.managed=app
   schedule()
 }
 A.mountApp=mount
 A.register('run',{label:'Run & terminal',detail:'Trusted dev server, API requests and a terminal',pause:false,
 async open(v){
   const {body,title,dock,signal}=v
   const id=work.info().id
   dock.classList.add('ws-cover')
   let run=null,offset=0,timer,output='',busy=false,term,fit,resize,terminalQueue='',typing=false
   const status=node('div','ws-row'),choose=node('div','ws-row'),log=node('pre','ws-log'),termBox=node('div','ws-terminal')
   const sub=node('small','ws-hint',approvedMessage),prompt=node('div','ws-approve'),extra=node('div','ws-content')
   const msg=node('span','ws-badge','No process')
   const hint=node('small','ws-hint','Waiting for a launch profile…')
   const open=button('View app',()=>mount(run),'play')
   const api=button('API',()=>toggleAPI())
   const outputs=button('Notebook results',async()=>{
     const result=await runRequest(run,'notebook_output')
     if(!v.live())return
     extra.hidden=false
     A.showNotebook(extra,result.book,true)
   })
   outputs.id='notebookResults';outputs.hidden=true
   const stop=button('Stop',stopRun,'close')
   stop.classList.add('ws-danger')
   for(const n of [stop,api,open,prompt,termBox,extra])n.hidden=true
   open.id='openManaged';api.id='appApi';stop.id='stopManaged';log.id='appLog'
   termBox.id='terminalView'
   log.textContent='Output will appear here.'
   status.append(msg,node('span','ws-spacer'),api,open,outputs,stop)
   body.append(status,choose,sub,prompt,extra,hint,termBox,log)
   function display(r){
     if(!v.live())return
     run=r
     if(!r){msg.textContent='Idle';return}
     const alive=r.running
     const ready=r.ready&&r.port&&alive
     title.textContent=r.kind+' · '+r.seconds+'s'
     msg.textContent=r.error?'Stopped':alive?(r.port?(r.ready?'127.0.0.1:'+r.port:'Starting…'):'Running'):'Exited'+(r.exit==null?'':' · '+r.exit)
     hint.textContent=r.error||[r.entry||'Local terminal',r.auto?'Sync after Pi finishes':'Manual sync','30 min idle timeout'].join(' · ')
     open.hidden=api.hidden=!ready;stop.hidden=!alive
     outputs.hidden=r.kind!=='notebook'||!!alive||r.exit==null
     choose.hidden=sub.hidden=!!alive
     if(!alive&&A.managed?.run.run===r.run)A.managed.detach()
     if(r.offset>offset){
       output=(output+r.log).slice(-64000)
       if(term)term.write(r.log)
       const bottom=log.scrollTop+log.clientHeight>=log.scrollHeight-24
       log.textContent=output
       if(bottom)log.scrollTop=log.scrollHeight
       offset=r.offset
     }
     if(!alive&&term){term.options.disableStdin=true}
   }
   function later(){clearTimeout(timer);if(v.live()&&run?.running)timer=setTimeout(poll,term?135:800)}
   async function poll(){
     if(!v.live()||!run?.running||work.info().id!==id)return
     if(document.hidden||busy)return later()
     busy=true
     try{display(await runRequest(run,'status',{offset}))}
     catch(e){if(v.live())alertError(e)}
     finally{busy=false;later()}
   }
   function clearTerm(){
     resize?.disconnect();term?.dispose();term=null;termBox.hidden=true;termBox.replaceChildren();log.hidden=false
   }
   async function terminal(){
     const {Terminal,FitAddon}=await loadTerminal()
     if(!v.live())return
     log.hidden=true;termBox.hidden=false
     term=new Terminal({fontSize:13,scrollback:1200,allowProposedApi:false,theme:{background:'#101318',foreground:'#e5edf3'}})
     fit=new FitAddon();term.loadAddon(fit);term.open(termBox)
     if(output)term.write(output)
     const flush=async()=>{
       if(typing||!v.live())return
       typing=true
       try{
         while(terminalQueue&&v.live()&&run?.running){
           const input=terminalQueue.slice(0,4096);terminalQueue=terminalQueue.slice(input.length)
           await runRequest(run,'input',{input,offset})
         }
       }catch(e){if(v.live())alertError(e)}
       finally{typing=false}
     }
     term.onData(text=>{if(text.length>1&&/[\r\n]/.test(text)&&!confirm('Send multiple lines to this terminal?'))return;terminalQueue+=text;flush()})
     resize=new ResizeObserver(()=>{
       if(!term||!run?.running)return
       fit.fit()
       runRequest(run,'input',{rows:term.rows,cols:term.cols,offset}).catch(alertError)
     })
     resize.observe(termBox)
     term.focus()
   }
   function toggleAPI(){
     extra.hidden=!extra.hidden
     if(extra.hidden)return
     const row=node('div','ws-row'),path=node('input','ws-note'),data=node('textarea'),result=node('pre')
     const method=select('Method',['GET','HEAD','POST','PUT','PATCH','DELETE'].map(k=>[k,k]),()=>{data.hidden=['GET','HEAD'].includes(method.value)})
     path.value='/';path.setAttribute('aria-label','API path');path.id='apiPath'
     data.placeholder='Optional JSON body';data.rows=3;data.hidden=true;data.id='apiData'
     data.setAttribute('aria-label','JSON request body')
     const send=button('Send request',async()=>{
       const write=!['GET','HEAD'].includes(method.value)
       if(write&&!confirm('Send '+method.value+' to this local app? It may change data.'))return
       send.disabled=true
       try{
         const res=await runRequest(run,'api',{path:path.value,method:method.value,body:write?data.value:'',confirm:write})
         let text=res.body
         try{text=JSON.stringify(JSON.parse(text),null,2)}catch{}
         result.textContent=[res.status+' · '+res.contentType,text,res.truncated?'Truncated at 96 KB':''].join('\n')
       }finally{send.disabled=false}
     })
     result.id='apiResponse'
     row.append(method,path,send);extra.replaceChildren(row,data,result)
   }
   async function stopRun(){
     stop.disabled=true
     try{
       if(A.managed)A.managed.detach(false)
       display(await runRequest(run,'stop'))
       extra.hidden=true;clearTerm();clearTimeout(timer)
     }finally{stop.disabled=false}
   }
   v.onExit(()=>{clearTimeout(timer);clearTerm()})
   const result=await work.request('profiles',{},signal)
   if(!v.live())return
   const profiles=result.profiles
   const list=select('Run profile',profiles.map((r,i)=>[i,[r.label,r.entry].filter(Boolean).join(' · ')]),()=>{prompt.hidden=true})
   list.id='runProfile'
   const preferred=profiles.findIndex(r=>r.entry===A.path&&!r.setup)
   if(preferred>=0)list.value=preferred
   else{
     const nearest=profiles.filter(r=>!r.setup&&r.kind!=='terminal'&&r.entry&&
       A.path.startsWith(r.entry.slice(0,r.entry.lastIndexOf('/')+1))).sort((a,b)=>
       b.entry.split('/').length-a.entry.split('/').length)[0]
     if(nearest)list.value=profiles.indexOf(nearest)
   }
   const review=button('Review launch',async()=>{
     const spec=profiles[list.value]
     const plan=await work.request('prepare',{kind:spec.kind,entry:spec.entry},signal)
     if(!v.live())return
     const cmd=node('pre','',plan.command+'\n\n'+plan.cwd+'\n'+plan.count+' project files · '+plan.digest+
       (plan.port?'\nHOST=127.0.0.1  PORT='+plan.port:'')+(plan.notes?'\n\n'+plan.notes:''))
     const row=node('div','ws-row'),auto=node('input');auto.type='checkbox'
     if(plan.port)row.append(field('Run future Pi edits automatically after each turn',auto))
     const approve=button('Approve & start',async()=>{
       approve.disabled=true
       try{
         const r=await work.request('start',{ticket:plan.ticket,confirm:true,auto:auto.checked})
         if(!v.live())return
         offset=0;output='';log.textContent='';prompt.hidden=true;extra.hidden=true
         clearTerm();display(r);later()
         if(r.kind==='terminal')await terminal()
       }finally{approve.disabled=false}
     },'play')
     approve.id='approveRun';approve.classList.add('ws-primary')
     row.append(node('span','ws-spacer'),button('Cancel',()=>{prompt.hidden=true}),approve)
     prompt.replaceChildren(cmd,row);prompt.hidden=false
   })
   review.id='reviewRun'
   choose.append(list,review)
   hint.textContent='Only approve trusted projects. Setup can download packages. Credentials in ordinary source files can be copied.'
   if(result.current){
     display(result.current)
     if(result.current.running&&result.current.kind==='terminal')await terminal()
     later()
   }
 }})
})()
