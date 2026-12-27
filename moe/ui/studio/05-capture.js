// Region, issue reports, design reviews and comparisons use the same
// capture pipeline. Never embed draft-supplied markup into the parent.
;(()=>{
 const A=window.warpStudio,{node,work,clamp,abort}=A
 const canvas=(w,h,limit=1920)=>{
   const k=Math.min(1,limit/Math.max(w,h)),c=document.createElement('canvas')
   c.width=Math.max(1,Math.round(w*k));c.height=Math.max(1,Math.round(h*k))
   return c
 }
 function scaled(img,limit=1280,rect){
   const {x,y,w,h}=rect||{x:0,y:0,w:img.naturalWidth||img.videoWidth||img.width,h:img.naturalHeight||img.videoHeight||img.height}
   const c=canvas(w,h,limit),ctx=c.getContext('2d')
   ctx.drawImage(img,x,y,w,h,0,0,c.width,c.height)
   return c
 }
 async function image(url){
   const im=new Image()
   im.src=url
   await im.decode()
   return im
 }
 async function pixels(blob){
   if(!(blob instanceof Blob)||blob.size>18000000||blob.type!=='image/png')throw Error('Expected a PNG from preview')
   const head=new DataView(await blob.slice(0,24).arrayBuffer())
   if(head.byteLength!==24||head.getUint32(0)!==0x89504e47||head.getUint32(12)!==0x49484452||
      head.getUint32(16)>4096||head.getUint32(20)>4096)throw Error('Invalid or oversized preview')
   const bmp=await createImageBitmap(blob)
   try{return scaled(bmp,1920)}finally{bmp.close()}
 }
 function encode(img,limit=1280,bytes=640000){
   if(bytes<2000)throw Error('Free up attachment space first.')
   for(const [size,q] of [[limit,.94],[limit,.8],[limit*.8,.76],[limit*.58,.68],[limit*.4,.58]]){
     const c=scaled(img,size),ctx=c.getContext('2d')
     ctx.globalCompositeOperation='destination-over';ctx.fillStyle='#fff';ctx.fillRect(0,0,c.width,c.height)
     const url=c.toDataURL('image/jpeg',q)
     if(url.length*.75<bytes)return url
   }
   throw Error('Capture too large. Remove a reference or choose a smaller area.')
 }
 async function tabCapture(){
   if(!navigator.mediaDevices?.getDisplayMedia||!window.CropTarget)throw Error('Tab capture needs Chrome or Edge on localhost.')
   const el=A.target(),token=A.epoch,active=A.active
   if(!el)throw Error('Choose a visual artifact first.')
   let stream
   A.studio.classList.add('ws-tab-shot')
   try{
     stream=await navigator.mediaDevices.getDisplayMedia({video:true,audio:false,preferCurrentTab:true,
       selfBrowserSurface:'include',surfaceSwitching:'exclude',monitorTypeSurfaces:'exclude'})
     const [track]=stream.getVideoTracks()
     if(token!==A.epoch||active!==A.active)throw abort()
     if(track.getSettings().displaySurface!=='browser'||!track.cropTo)throw Error('Choose this Work tab to capture just the preview.')
     // No uncropped frame is ever read, even if the user chooses a different tab.
     await track.cropTo(await CropTarget.fromElement(el))
     const video=node('video')
     video.muted=true;video.srcObject=stream
     await video.play()
     await new Promise((ok,fail)=>{
       const id=setTimeout(()=>fail(Error('No tab frame received.')),3500)
       video.requestVideoFrameCallback(()=>{clearTimeout(id);ok()})
     })
     if(token!==A.epoch||active!==A.active)throw abort()
     return {image:scaled(video,1920),w:el.clientWidth,h:el.clientHeight,kind:'Tab pixels'}
   }finally{
     A.studio.classList.remove('ws-tab-shot')
     for(const t of stream?.getTracks()||[])t.stop()
   }
 }
 async function capture(kind){
   const epoch=A.epoch,target=A.target()
   if(!target)throw Error('Open a page, graphic or video to take a capture.')
   let result
   if(kind==='tab')result=await tabCapture()
   else if(A.managed)result=await A.managed.snapshot(kind==='record')
   else if(A.frame){
     if(!A.interactive())throw Error('Unsaved HTML runs without the inspector. Use Capture tab for these pixels, or Reset to inspect the saved draft.')
     let shot
     // Pausing live updates changes the toolbar width. On a narrow screen
     // it can wrap before the iframe's next resize event.
     for(let attempt=0;attempt<3;attempt++){
       await new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))
       if(epoch!==A.epoch||!target.isConnected)throw abort()
       shot=await A.send('capture',{redactFields:kind==='record'},8500)
       if(shot.w===target.clientWidth&&shot.h===target.clientHeight)break
     }
     if(shot.w!==target.clientWidth||shot.h!==target.clientHeight)throw Error('Viewport changed. Take a fresh capture.')
     result={image:await pixels(shot.blob),kind:'Page snapshot',w:shot.w,h:shot.h,
       x:Number.isFinite(shot.x)?shot.x:0,y:Number.isFinite(shot.y)?shot.y:0,warning:A.clean(shot.warning)}
   }else{
     if(target.tagName==='VIDEO'||target.dataset.capture==='wave'){
       const media=stageMedia(target)
       if(media)media.pause()
     }
     if(target.decode)await target.decode()
     const w=target.naturalWidth||target.videoWidth||target.width,h=target.naturalHeight||target.videoHeight||target.height
     if(!w||!h)throw Error('Wait for the image to load.')
     result={image:scaled(target,1920),w,h,kind:target.tagName==='VIDEO'?'Frame at '+target.currentTime.toFixed(2)+' s':'Image'}
   }
   if(epoch!==A.epoch)throw abort()
   return {...result,path:A.path,epoch}
 }
 function stageMedia(target){return target.closest('.ws-file')?.querySelector('video,audio')}
 function items(pairs){
   const {bytes,room,vision,busy}=work.info()
   if(busy)throw Error('Pi is busy. Keep this view open to attach when idle, or add text only.')
   if(!vision)throw Error('Native vision must be enabled to attach images.')
   if(room<pairs.length)throw Error('Remove an image first. Up to four images fit in one prompt.')
   return pairs.map(([name,img])=>({name:name+'.jpg',image:encode(img,1280,Math.min(bytes/pairs.length-100,1100000))}))
 }
 function png(c,name='preview.png'){c.toBlob(b=>b?A.save(b,name):A.alertError(Error('Could not export this image.')),'image/png')}
 Object.assign(A,{canvas,scaled,image,encode,capture,items,png})
})()
