// All code in ui/frame executes with the untrusted draft's privileges.
// Parent commands never contain session keys, shell commands or file contents.
;(()=>{
 const handlers=new Map()
 const send=msg=>parent.postMessage(msg,'*')
 const emit=(name,value)=>send({warpStudio:'event',name,value})
 const short=(str,max=180)=>String(str||'').replace(/[\x00-\x1f]/g,' ').trim().slice(0,max)
 const rect=e=>{const {x,y,width,height}=e.getBoundingClientRect();return {x,y,width,height}}
 function selector(el){
   const parts=[]
   for(;el?.localName&&parts.length<7;el=el.parentElement){
     if(el.id){parts.unshift('#'+CSS.escape(el.id));break}
     let item=CSS.escape(el.localName)
     if(el.classList.length&&el.classList[0].length<48)item+='.'+CSS.escape(el.classList[0])
     const p=el.parentElement
     if(p&&p.querySelectorAll(':scope > '+item).length>1)item+=':nth-child('+(Array.prototype.indexOf.call(p.children,el)+1)+')'
     parts.unshift(item)
   }
   return parts.join(' > ').slice(0,300)
 }
 function sensitive(e){
   return !!e?.closest?.('[data-private],[autocomplete^="cc-"],input[type="password"],input[type="hidden"],input[type="file"],[autocomplete="one-time-code"]')||
    /passw|token|secret|credit|card.?num|cvv|auth|api.?key|otp/i.test([e?.name,e?.id,e?.autocomplete].join(' '))
 }
 const frame=window.__warpFrame={
   on:(name,fn)=>handlers.set(name,fn),emit,short,rect,selector,sensitive,
   dispatch:(command,args)=>{
     if(!handlers.has(command))throw Error('Unsupported preview command')
     return handlers.get(command)(args||{})
   },
   now:performance.now.bind(performance),raf:requestAnimationFrame.bind(window)
 }
 addEventListener('message',async e=>{
   const d=e.data
   if(e.source!==parent||e.origin!==location.origin||d?.warpStudio!=='request'||!Number.isSafeInteger(d.id))return
   try{send({warpStudio:'response',id:d.id,value:await frame.dispatch(d.command,d.args)})}
   catch(err){send({warpStudio:'response',id:d.id,error:short(err?.message||'Could not inspect page')})}
 })
 frame.on('report',()=>({title:short(document.title),text:short(document.body?.innerText,800),
   w:innerWidth,h:innerHeight,x:Math.round(scrollX),y:Math.round(scrollY),canvases:document.querySelectorAll('canvas').length}))
 frame.on('regions',({boxes})=>boxes.slice(0,12).map(b=>{
   const x=innerWidth*b.x,y=innerHeight*b.y,w=innerWidth*b.w,h=innerHeight*b.h
   const names=[]
   for(const [u,v] of [[.5,.5],[.25,.25],[.75,.25],[.25,.75],[.75,.75]]){
     const el=document.elementFromPoint(x+u*w,y+v*h)
     if(!el||el===document.body||el===document.documentElement||sensitive(el))continue
     const sel=selector(el)
     if(sel&&!names.includes(sel))names.push(sel)
   }
   return names.slice(0,3)
 }))
})()
