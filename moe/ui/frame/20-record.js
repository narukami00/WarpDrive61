// Record only explicit sessions. Input text is opt-in. Never collect password,
// token, or payment fields or capture typed characters from editable controls.
;(()=>{
 const F=window.__warpFrame
 let recording=null
 function step(action,merge=false){
   const r=recording
   if(!r)return
   const t=Math.round(F.now()-r.started)
   const prev=r.actions.at(-1)
   if(merge&&prev?.type===action.type&&prev.selector===action.selector){
     if(action.type==='wheel'&&t-prev.at<450){
       prev.dx+=action.dx;prev.dy+=action.dy;prev.at=t;return
     }
     if(action.type==='fill'){Object.assign(prev,action,{at:t});return}
   }
   if(r.actions.length>=20){r.truncated=true;return}
   r.actions.push({...action,at:t})
 }
 const editable=e=>e?.closest?.('input,textarea,select,[contenteditable]')
 function target(el){
   if(!el?.getBoundingClientRect||F.sensitive(el))return ''
   return F.selector(el)
 }
 function position(e,el){
   const r=el.getBoundingClientRect()
   if(!r.width||!r.height)return {}
   const frac=(d,w)=>Math.min(.999,Math.max(0,Math.round(d*1000/w)/1000))
   return {x:frac(e.clientX-r.left,r.width),y:frac(e.clientY-r.top,r.height)}
 }
 F.on('record',({values})=>{
   recording?.control.abort()
   const control=new AbortController(),r=recording={control,started:F.now(),actions:[],errors:[],omitted:0,viewport:{width:innerWidth,height:innerHeight}}
   const watch=(name,fn)=>addEventListener(name,fn,{capture:true,signal:control.signal})
   let start=null
   const held=new Map()
   watch('pointerdown',e=>{
     start=null
     if(e.button!==0||!target(e.target))return
     start={selector:target(e.target),x:e.clientX,y:e.clientY,offset:position(e,e.target),id:e.pointerId}
   })
   watch('pointerup',e=>{
     const a=start;start=null
     if(!a||e.pointerId!==a.id)return
     const dx=Math.round(e.clientX-a.x),dy=Math.round(e.clientY-a.y)
     if(Math.hypot(dx,dy)>6)step({type:'drag',selector:a.selector,dx,dy,...a.offset})
     else step({type:'click',selector:a.selector,...a.offset})
   })
   watch('keydown',e=>{
     if(e.repeat||e.metaKey||e.ctrlKey||e.altKey||F.sensitive(e.target))return
     if(editable(e.target)&&!['Tab','Enter','Escape'].includes(e.key))return
     if(!/^(Arrow(Left|Up|Down|Right)|Escape|Tab|Enter|Backspace|Delete| |[a-zA-Z0-9])$/.test(e.key))return
     step({type:'press',key:e.key===' '?'Space':e.key})
     held.set(e.code,r.actions.at(-1))
   })
   watch('keyup',e=>{
     const action=held.get(e.code)
     if(action?.type==='press')action.ms=Math.min(1500,Math.round(F.now()-r.started-action.at))
     held.delete(e.code)
   })
   watch('input',e=>{
     const el=e.target,selector=target(el)
     if(!editable(el))return
     if(!selector||!values||typeof el.value!=='string'||el.value.length>512){r.omitted++;return}
     if(el.matches('input[type=checkbox],input[type=radio]'))return
     step({type:el.tagName==='SELECT'?'select':'fill',selector,value:el.value},true)
   })
   watch('wheel',e=>{
     const selector=target(e.target)
     if(selector)step({type:'wheel',selector,dx:Math.round(e.deltaX),dy:Math.round(e.deltaY),...position(e,e.target)},true)
   })
   watch('error',e=>{if(r.errors.length<8)r.errors.push(F.short(e.message||'Resource error'))})
   watch('unhandledrejection',e=>{if(r.errors.length<8)r.errors.push(F.short(e.reason?.message||e.reason))})
   return {viewport:r.viewport}
 })
 F.on('finishRecord',({peek})=>{
   const r=recording
   if(!r)throw Error('The page changed during recording. Start again on the new page.')
   if(!peek){r.control.abort();recording=null}
   return {viewport:r.viewport,actions:r.actions,errors:r.errors,omitted:r.omitted,
     elapsed:Math.round(F.now()-r.started),truncated:!!r.truncated}
 })
 function network(err,url){
   const r=recording
   if(!r||r.errors.length>=8)return
   try{r.errors.push(F.short(err+' · '+new URL(url,location.href).pathname))}catch{}
 }
 const request=window.fetch
 const base=window!==top&&location.pathname.match(/^\/preview\/[a-f0-9]{32}(?=\/)/)?.[0]
 const local=url=>base&&typeof url==='string'&&/^\/(?!\/|\\|preview\/)/.test(url)?base+url:url
 window.fetch=function(...args){
   args[0]=local(args[0])
   const pending=request.apply(this,args)
   if(recording){
     const r=recording
     pending.then(res=>{if(recording===r&&!res.ok)network('HTTP '+res.status,res.url)},
       ()=>{if(recording===r)network('Failed request',args[0]?.url||args[0])})
   }
   return pending
 }
 const open=XMLHttpRequest.prototype.open
 XMLHttpRequest.prototype.open=function(method,url,...args){
   url=local(url)
   if(recording){
     const r=recording
     this.addEventListener('loadend',()=>{if(recording===r&&(this.status===0||this.status>=400))network('HTTP '+this.status,url)},{once:true})
   }
   return open.call(this,method,url,...args)
 }
})()
