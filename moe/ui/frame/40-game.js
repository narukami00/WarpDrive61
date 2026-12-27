// Let the draft keep its own animation loop. Only its paint callbacks use
// the virtual clock. Native scheduling still drives the inspector and captures.
;(()=>{
 const F=window.__warpFrame,cancel=cancelAnimationFrame.bind(window)
 const queue=new Map(),patched=[],animations=new Map(),media=new Map()
 let next=0,started=false,paused=false,rate=1,advancing=false
 let real=F.now(),virtual=real,adjusted=false,draws=0,calls=0,last=-1,frames=0
 let recent=[],stats=[],touched=new Set(),held=new WeakMap(),freezing=null
 function clock(at=F.now()){
   return adjusted?virtual+(paused?0:(at-real)*rate):at
 }
 function change(){
   virtual=clock();real=F.now();adjusted=true
   // Keep games using performance.now() on the same time scale as rAF.
   try{if(performance.now!==clockNow)Object.defineProperty(performance,'now',{value:clockNow,configurable:true,writable:true})}catch{}
 }
 function clockNow(){return clock()}
 function count(t){
   if(!started||last===t)return
   if(last>=0&&t>last&&t-last<1000){
     stats.push([t-last,draws,calls])
     if(stats.length>100)stats.shift()
   }
   last=t;frames++;draws=0;calls=0
 }
 function schedule(r){
   if(paused||r.native!=null)return
   r.native=F.raf(t=>{
     r.native=null
     if(paused||!queue.delete(r.id))return
     count(t);r.fn.call(window,clock(t))
   })
 }
 window.requestAnimationFrame=fn=>{
   if(typeof fn!=='function')throw new TypeError('Expected animation callback')
   const r={id:++next,fn,native:null}
   queue.set(next,r);schedule(r)
   return r.id
 }
 window.cancelAnimationFrame=id=>{
   const r=queue.get(+id)
   if(!r)return
   if(r.native!=null)cancel(r.native)
   queue.delete(+id)
 }
 function instrument(proto,names,webgl){
   if(!proto)return
   for(const key of names){
     const fn=proto[key]
     if(typeof fn!=='function')continue
     const wrap=function(...args){
       if(webgl){
         if(key!=='clear')draws++
         if(paused||freezing)touched.add(this.canvas)
       }
       else calls++
       return fn.apply(this,args)
     }
     try{proto[key]=wrap;patched.push(()=>{if(proto[key]===wrap)proto[key]=fn})}catch{}
   }
 }
 function start(){
   if(started)return
   frames=0;recent=[];stats=[];last=-1;draws=calls=0;started=true
   const methods=['clear','drawArrays','drawElements','drawArraysInstanced','drawElementsInstanced','drawRangeElements']
   for(const gl of [window.WebGLRenderingContext,window.WebGL2RenderingContext])instrument(gl?.prototype,methods,true)
   instrument(window.CanvasRenderingContext2D?.prototype,['fill','stroke','fillRect','strokeRect','drawImage','fillText','strokeText','putImageData'],false)
 }
 function restyle(){
   for(const a of document.getAnimations()){
     if(!animations.has(a)){
       if(a.playState!=='running')continue
       animations.set(a,a.playbackRate)
     }
     a.playbackRate=animations.get(a)*rate
     if(paused)a.pause();else a.play()
   }
   for(const el of document.querySelectorAll('video,audio')){
     if(!media.has(el)){
       if(el.paused)continue
       media.set(el,el.playbackRate)
     }
     try{
       el.playbackRate=media.get(el)*rate
       if(paused)el.pause();else el.play().catch(()=>{})
     }catch{}
   }
   if(rate===1&&!paused){animations.clear();media.clear()}
 }
 function freeze(){
   if(paused)return
   change();paused=true
   for(const r of queue.values()){
     if(r.native!=null)cancel(r.native)
     r.native=null
   }
   restyle()
 }
 function keepBuffers(){
   // Take a bounded copy before Chrome discards non-preserved WebGL buffers.
   let available=12000000
   for(const el of touched){
     if(!el?.width||!el?.height||el.width*el.height>available)continue
     available-=el.width*el.height
     try{
       const c=document.createElement('canvas');c.width=el.width;c.height=el.height
       c.getContext('2d').drawImage(el,0,0)
       held.set(el,c)
     }catch{}
   }
   touched.clear()
 }
 function pauseOnFrame(){
   if(paused||!queue.size)return freeze()
   if(freezing)return freezing
   const promise=new Promise(ok=>F.raf(()=>{
     if(freezing===promise){
       freezing=null;freeze();keepBuffers()
     }
     ok()
   }))
   return freezing=promise
 }
 function resume(){
   freezing=null;touched.clear()
   if(!paused)return
   change();paused=false;last=-1;held=new WeakMap()
   for(const r of queue.values())schedule(r)
   restyle()
 }
 function step(){
   freeze()
   if(advancing)return
   advancing=true
   try{
     virtual+=1000/60
     count(F.now())
     for(const a of animations.keys())if(a.currentTime!=null)a.currentTime+=1000/60
     for(const el of media.keys())if(Number.isFinite(el.duration))el.currentTime=Math.min(el.currentTime+1/60,el.duration)
     const items=Array.from(queue.values())
     for(const r of items)if(queue.delete(r.id)){
       try{r.fn.call(window,virtual)}catch(err){window.reportError(err)}
     }
     keepBuffers()
   }finally{advancing=false}
 }
 F.held=el=>paused&&held.get(el)||el
 async function views(){
   const hook=window.__inspect
   if(typeof hook?.views!=='function'||typeof hook.setView!=='function')return []
   const list=await hook.views()
   return Array.isArray(list)?list.filter(n=>typeof n==='string'&&n.length<=70).slice(0,20):[]
 }
 function metrics(){
   const now=F.now()
   recent=stats.slice(-30)
   const mean=i=>recent.reduce((s,r)=>s+r[i],0)/Math.max(1,recent.length)
   return {paused,rate,frames,ms:mean(0),fps:paused||now-last>700||!mean(0)?0:1000/mean(0),draws:mean(1),calls:mean(2),
     graph:stats.map(r=>r[0]),canvases:document.querySelectorAll('canvas').length,
     collisions:typeof window.__inspect?.setCollisions==='function',debug:typeof window.__inspect?.setDebug==='function'}
 }
 F.on('metrics',metrics)
 F.on('game',async({action,value})=>{
   switch(action){
     case 'open':start();return {...metrics(),views:await views()}
     case 'pause':await pauseOnFrame();break
     case 'resume':resume();break
     case 'step':step();break
     case 'rate':
       if(![.1,.25,.5,1,1.5,2].includes(value))throw Error('Unsupported playback speed')
       change();rate=value;restyle();break
     case 'camera':
       if(!(await views()).includes(value))throw Error('Unknown view')
       await window.__inspect.setView(value);break
     case 'collisions':await window.__inspect?.setCollisions?.(!!value);break
     case 'debug':await window.__inspect?.setDebug?.(!!value);break
     case 'close':
       if(rate!==1){change();rate=1;restyle()}
       resume();started=false
       while(patched.length)patched.pop()()
       animations.clear();media.clear();touched.clear()
       break
     default:throw Error('Unknown player control')
   }
   return metrics()
 })
})()
