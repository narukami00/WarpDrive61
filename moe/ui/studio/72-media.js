// Only decode a bounded interval of sound into memory. Waveform rendering
// uses a mono offline context, so it never starts the user's audio output.
;(()=>{
 const A=window.warpStudio,{node,button,field,select,clamp}=A
 const fmt=secs=>Number.isFinite(secs)?Math.floor(secs/60)+':'+(secs%60).toFixed(2).padStart(5,'0'):'0:00.00'
 for(const type of ['audio','video'])A.renderers[type]=({el,doc,note,cleanup,signal})=>{
   const video=type==='video',player=node(type),bar=node('div','ws-row')
   player.controls=true;player.preload='metadata';player.playsInline=true
   const wave=A.canvas(1200,225),g=wave.getContext('2d'),status=node('output','ws-stamp')
   const adjust=n=>{player.pause();player.currentTime=clamp(player.currentTime+n,0,player.duration||0)}
   const speed=select('Playback rate',[.25,.5,.75,1,1.25,1.5,2].map(x=>[x,x+'×']),x=>{player.playbackRate=+x})
   speed.value='1'
   wave.className='ws-wave';wave.hidden=true
   wave.setAttribute('aria-label','Audio waveform · click to seek')
   let mark=null,peaks=null
   const start=button('Mark in',()=>{
     player.pause();mark=mark==null?player.currentTime:null
     start.setAttribute('aria-pressed',String(mark!=null));draw()
   },'pin')
   const ask=button('Ask at time',()=>{player.pause();A.prompt('Review this point in the clip.')},'next')
   ask.id='askTimestamp'
   const stamp=()=>mark==null?fmt(player.currentTime):[mark,player.currentTime].sort((a,b)=>a-b).map(fmt).join(' – ')
   doc.context=()=>stamp()
   bar.append(status,node('span','ws-spacer'),speed,button('Back 0.1s',()=>adjust(-.1)),button('Forward 0.1s',()=>adjust(.1)),start,ask)
   el.append(player,wave,bar)
   function draw(){
     status.textContent=stamp()+'  /  '+fmt(player.duration)
     if(!peaks)return
     const {width:w,height:h}=wave
     g.fillStyle='#101b29';g.fillRect(0,0,w,h)
     const x=w*player.currentTime/player.duration
     if(mark!=null){
       const first=mark*w/player.duration
       g.fillStyle='#273b4c';g.fillRect(first,0,x-first,h)
     }
     for(let i=0;i<peaks.length;i++){
       const z=Math.max(1,peaks[i]*(h-16))
       g.fillStyle=i*3<=x?'#55e1bf':'#6485a1';g.fillRect(i*3,h/2-z/2,2,z)
     }
     g.fillStyle='#ffd095';g.fillRect(x,0,3,h)
   }
   wave.onclick=e=>{
     const rect=wave.getBoundingClientRect()
     player.currentTime=clamp((e.clientX-rect.left)/rect.width,0,1)*player.duration
     draw()
   }
   async function decode(){
     if(!Number.isFinite(player.duration)||player.duration>900||!player.duration)return
     try{
       const r=await fetch(doc.liveUrl,{signal})
       if(!r.ok||+r.headers.get('Content-Length')>24*1024*1024)return
       const ctx=new OfflineAudioContext(1,1,8000)
       const buffer=await ctx.decodeAudioData(await r.arrayBuffer())
       if(signal.aborted||!buffer.length)return
       const channel=buffer.getChannelData(0),bucket=Math.ceil(channel.length/400)
       peaks=new Float32Array(400)
       for(let i=0;i<channel.length;i++)peaks[Math.floor(i/bucket)]=Math.max(peaks[Math.floor(i/bucket)],Math.abs(channel[i]))
       wave.hidden=false;draw()
       if(!video){wave.dataset.capture='wave';A.updateTarget()}
     }catch{ /* The browser may support playback without exposing an audio track. */ }
   }
   function playable(value){
     for(const b of bar.querySelectorAll('button,select'))b.disabled=!value
   }
   playable(false)
   player.onloadedmetadata=()=>{
     if(signal.aborted)return
     playable(true)
     if(video){player.dataset.capture='frame';A.updateTarget()}
     note('Choose a time or set Mark in, then seek to the end of the interval.')
     draw();decode()
   }
   player.ontimeupdate=player.onseeked=draw
   player.onerror=()=>{if(!signal.aborted)note('Unable to play this codec in the browser. Try MP4, WebM, MP3 or WAV.')}
   player.src=doc.liveUrl
   cleanup(()=>{player.pause();player.removeAttribute('src');player.load()})
 }
})()
