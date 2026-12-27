// Player tools for rAF-driven prototypes and the bundled 3D and shader viewers.
;(()=>{
 const A=window.warpStudio,{node,button,select,field,wrap,clean,clamp}=A
 A.register('game',{label:'Frame lab',detail:'Pause, step, profile and capture games or 3D views',collapse:true,
 available:a=>a.interactive(),
 async open(v){
   const {title,body}=v
   const row=node('div','ws-row'),stats=node('small','ws-hint'),views=node('div','ws-row'),samples=node('div','ws-row ws-samples')
   const plot=A.canvas(190,32),cx=plot.getContext('2d')
   plot.className='ws-fps'
   const output=node('div','ws-row')
   let timer,latest={},colliders=false,debug=false,shooting=false
   const send=(action,value)=>A.send('game',{action,value},6000)
   async function action(key,value){
     const data=await send(key,value)
     if(v.live())show(data)
     return data
   }
   const pause=button('Pause',()=>action('pause'),'pause'),play=button('Resume',()=>action('resume'),'play')
   const step=button('Advance one frame',()=>action('step'),'step',true)
   const speed=select('Playback speed',[.1,.25,.5,1,1.5,2].map(n=>[n,n+'×']),x=>action('rate',+x))
   const full=button('Toggle full screen',async()=>{
     if(document.fullscreenElement)return document.exitFullscreen()
     await A.studio.requestFullscreen()
   },'full',true)
   const shoot=button('Burst',burst,'capture')
   const record=button('Record inputs',()=>A.enter('record'),'record',true)
   record.hidden=A.doc.type!=='html'&&!A.managed
   const attach=button('Send sequence',()=>A.prompt('Review this frame sequence. '+summary,A.items([['frames',A.contactSheet(stills)]])),'next')
   const mode=select('Capture sequence',[['motion','4 frames'],['views','Camera tour']])
   let stills=[],summary=''
   attach.hidden=true;step.id='stepFrame';shoot.id='burstFrames';attach.id='sendFrames'
   row.append(pause,play,step,speed,plot,node('span','ws-spacer'),mode,shoot,record,full)
   body.append(row,stats,views,samples,output)
   const note=node('small','ws-hint','Controls requestAnimationFrame, CSS animations and media. Independent clocks, timers and workers can continue.')
   output.append(note,node('span','ws-spacer'),attach)
   function show(m){
     latest=m
     pause.hidden=!!m.paused;play.hidden=!pause.hidden
     speed.value=String(m.rate)
     title.textContent=m.paused?'Paused':Math.round(+m.fps||0)+' fps'
     const n=k=>clamp(Math.round(+m[k]||0),0,1e9)
     stats.textContent=n('ms')+' ms / frame   ·   '+n('draws')+' GL draws   ·   '+n('calls')+' 2D draws   ·   '+n('canvases')+' canvas   ·   '+n('frames')+' frames'
     cx.clearRect(0,0,plot.width,plot.height)
     cx.fillStyle='#7e8a9c80';cx.fillRect(0,23,190,1)
     const graph=Array.isArray(m.graph)?m.graph.slice(-95):[]
     graph.forEach((dt,i)=>{
       const h=clamp(Math.round(+dt*.48),1,32)
       cx.fillStyle=dt>25?'#e69953':'#49c9ad';cx.fillRect(190-(graph.length-i)*2,32-h,1.7,h)
     })
   }
   async function poll(){
     if(!v.live())return
     if(!shooting&&!document.hidden){
       try{const r=await A.send('metrics');if(v.live())show(r)}
       catch(e){if(v.live())title.textContent='Waiting for scene'}
     }
     if(v.live())timer=setTimeout(poll,A.managed?900:420)
   }
   async function camera(view){
     if(!view)return
     await action('camera',view)
     if(latest.paused)await action('step')
     await new Promise(r=>setTimeout(r,125))
   }
   let list=[]
   async function burst(){
     if(shooting)return
     const original=latest.paused
     const tour=mode.value==='views',labels=tour?list.slice(0,6):['1','2','3','4']
     const results=[]
     shooting=true;shoot.disabled=true;attach.hidden=true
     samples.replaceChildren()
     const start=performance.now(),times=[]
     try{
       for(const label of labels){
         if(!v.live())return
         if(tour)await camera(label)
         else if(original)await action('step')
         else if(results.length)await new Promise(r=>setTimeout(r,115))
         if(!v.live())return
         times.push(Math.round(performance.now()-start))
         const shot=await A.capture()
         if(!v.live())return
         const c=A.scaled(shot.image,1050)
         const b=button('Download frame '+label,()=>A.png(c,'frame-'+(labels.indexOf(label)+1)+'.png'))
         b.prepend(A.scaled(c,145));b.lastChild.textContent=label
         samples.append(b);results.push(c)
       }
       stills=results;summary=tour?'Camera views in order · '+labels.join(', '):original?'4 consecutive 60 Hz steps':'Capture times in ms · '+times.join(', ')
       note.textContent=summary;attach.hidden=false
     }finally{shooting=false;shoot.disabled=false}
   }
   v.onExit(()=>{
     clearTimeout(timer)
     if(colliders)send('collisions',false).catch(()=>{})
     if(debug)send('debug',false).catch(()=>{})
     send('close').catch(()=>{})
     if(document.fullscreenElement===A.studio)document.exitFullscreen().catch(()=>{})
   })
   const first=await action('open')
   if(!v.live())return
   list=(Array.isArray(first.views)?first.views:[]).map(n=>clean(n,70)).filter(Boolean).slice(0,20)
   mode.hidden=!list.length
   if(list.length)views.append(field('Camera',select('Camera angle',[['','Current'],...list.map(k=>[k,k])],camera)))
   if(first.collisions||first.debug){
     for(const [id,label] of [['collisions','Collision shapes'],['debug','Debug overlay']]){
       if(!first[id])continue
       const b=button(label,async()=>{
         const val=b.getAttribute('aria-pressed')!=='true'
         await action(id,val);b.setAttribute('aria-pressed',String(val))
         if(id==='collisions')colliders=val;else debug=val
       })
       views.append(b)
     }
   }
   views.hidden=!views.childNodes.length
   await poll()
 }})
})()
