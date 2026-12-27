// Selection coordinates stay normalized to the frozen image. Resize and
// display scale must not change what Pi receives.
;(()=>{
 const A=window.warpStudio,{node,button,select,work,clamp,wrap}=A
 const kinds={box:'Rectangle',lasso:'Lasso',brush:'Brush',arrow:'Arrow',pin:'Pin'}
 const colors=['#ff5147','#ffd14a','#16d8ac','#55bfff','#c884ff']
 function region(mark,w,h){
   const xs=mark.points.map(p=>p[0]),ys=mark.points.map(p=>p[1])
   const pad=mark.kind==='pin'?Math.min(w,h)*.09:mark.kind==='brush'?12:0
   const x=clamp(Math.min(...xs)-pad/w,0,1),y=clamp(Math.min(...ys)-pad/h,0,1)
   const right=clamp(Math.max(...xs)+pad/w,0,1),bottom=clamp(Math.max(...ys)+pad/h,0,1)
   return {x,y,w:Math.max(right-x,1/w),h:Math.max(bottom-y,1/h)}
 }
 function paint(c,image,marks){
   const {width:w,height:h}=c,g=c.getContext('2d')
   const unit=clamp(Math.max(w,h)/620,1,4)
   g.clearRect(0,0,w,h);g.drawImage(image,0,0,w,h)
   marks.forEach((m,i)=>{
     const p=m.points.map(([x,y])=>[x*w,y*h]),[x,y]=p[0],[u,v]=p.at(-1)
     g.save();g.strokeStyle=m.color;g.lineWidth=2.4*unit;g.lineJoin='round';g.lineCap='round'
     g.shadowBlur=2*unit;g.shadowColor='#0009'
     g.beginPath()
     if(m.kind==='box')g.rect(x,y,u-x,v-y)
     if(m.kind==='arrow'){
       g.moveTo(x,y);g.lineTo(u,v)
       const a=Math.atan2(v-y,u-x)
       for(const d of [-.52,.52]){g.moveTo(u,v);g.lineTo(u-Math.cos(a+d)*14*unit,v-Math.sin(a+d)*14*unit)}
     }
     if(m.kind==='brush'||m.kind==='lasso'){
       g.moveTo(x,y)
       for(const [qx,qy] of p.slice(1))g.lineTo(qx,qy)
       if(m.kind==='brush'){g.lineWidth=14*unit;g.globalAlpha=.52}
       else g.closePath()
     }
     g.stroke()
     if(['box','lasso'].includes(m.kind)){g.fillStyle=m.color+'18';g.fill()}
     g.restore()
     const r=10*unit,rx=clamp(x,r+1,w-r-1),ry=clamp(y,r+1,h-r-1)
     g.save();g.beginPath();g.arc(rx,ry,r,0,Math.PI*2);g.fillStyle=m.color;g.fill()
     g.strokeStyle='white';g.lineWidth=1.3*unit;g.stroke()
     g.fillStyle='#151923';g.font='bold '+Math.round(11.5*unit)+'px system-ui';g.textAlign='center';g.textBaseline='middle'
     g.fillText(m.number||i+1,rx,ry);g.restore()
   })
 }
 function crop(image,box){
   const {width:w,height:h}=image
   const pad=Math.max(8,Math.min(w,h)*.018)
   const x=Math.max(0,Math.floor(box.x*w-pad)),y=Math.max(0,Math.floor(box.y*h-pad))
   const right=Math.min(w,Math.ceil((box.x+box.w)*w+pad)),bottom=Math.min(h,Math.ceil((box.y+box.h)*h+pad))
   return A.scaled(image,1080,{x,y,w:right-x,h:bottom-y})
 }
 function contactSheet(list){
   if(list.length===1)return list[0]
   const cols=Math.min(3,Math.ceil(Math.sqrt(list.length))),rows=Math.ceil(list.length/cols)
   const w=Math.floor(1260/cols),h=Math.min(580,Math.floor(1260/rows)),c=A.canvas(w*cols,h*rows)
   const g=c.getContext('2d');g.fillStyle='#14181b';g.fillRect(0,0,c.width,c.height)
   list.forEach((img,i)=>{
     const s=Math.min((w-16)/img.width,(h-38)/img.height),x=i%cols*w,y=Math.floor(i/cols)*h
     g.drawImage(img,x+(w-img.width*s)/2,y+28+(h-32-img.height*s)/2,img.width*s,img.height*s)
     g.fillStyle='white';g.font='bold 18px system-ui';g.fillText('#'+(i+1),x+10,y+22)
   })
   return c
 }
 Object.assign(A,{paint,region,crop,contactSheet})
 A.register('region',{label:'Mark up',detail:'Box, lasso, brush, arrows and numbered notes',available:a=>a.canCapture(),
 async open(v){
   const {title,body,layer,signal,options}=v
   let shot,kind='box',drawing,color=colors[0],marks=[],selected=0,turn=0,gesture,zoom=1
   const past=[],future=[]
   const cover=layer('ws-freeze'),c=node('canvas'),bar=node('div','ws-row'),notes=node('div','ws-row'),actions=node('div','ws-row')
   const tabs=new Map()
   const notice=node('small','ws-hint','Drag around a detail or place a pin. Add up to 12 notes.')
   c.id='markupImage';c.hidden=true;c.setAttribute('aria-label','Frozen preview. Draw a region or press Space to add a box. Arrow keys move it. Plus or minus resizes it. Enter edits the note.')
   c.tabIndex=0
   const viewport=node('div','ws-artboard')
   cover.append(viewport);viewport.append(c)
   cover.classList.add('ws-scroll')
   const pal=node('input','ws-color');pal.type='color';pal.value=color;pal.title='Mark color';pal.setAttribute('aria-label',pal.title)
   let recoloring=false,scrolling=null
   pal.onchange=pal.onblur=()=>{recoloring=false}
   pal.oninput=()=>{
     color=pal.value
     if(kind==='move'&&marks[selected]){
       if(!recoloring){remember();recoloring=true}
       marks[selected].color=color;update()
     }
   }
   for(const [key,name] of Object.entries(kinds)){
     const b=button(name,()=>{kind=key;update()},key,true)
     b.dataset.mark=key;bar.append(b);tabs.set(key,b)
   }
   function backup(){
     return {marks:marks.map(({pending,...m})=>({...m})),selected}
   }
   function remember(){
     past.push(backup());future.length=0
     if(past.length>35)past.shift()
   }
   function restore(from,to){
     if(!from.length||gesture||drawing)return
     to.push(backup())
     const r=from.pop();marks=r.marks;selected=r.selected
     for(const mark of marks)if(!mark.hints)identify(mark)
     update()
   }
   const move=button('Move or resize marks',()=>{kind='move';update()},'move',true)
   move.dataset.mark='move';tabs.set('move',move);bar.prepend(move)
   const hand=button('Pan zoomed preview',()=>{kind=kind==='pan'?'box':'pan';update()},'hand',true)
   hand.hidden=true;tabs.set('pan',hand)
   const undo=button('Undo last mark',()=>restore(past,future),'undo',true)
   const redo=button('Redo mark',()=>restore(future,past),'redo',true)
   function exportImage(){
     const clean=A.canvas(c.width,c.height)
     paint(clean,shot.image,marks)
     return clean
   }
   const save=button('Download marked image',()=>A.png(exportImage(),'marked-preview.png'),'save',true)
   const zoomLevel=select('Zoom preview',[[1,'Fit'],[1.5,'150%'],[2,'200%'],[3,'300%'],[4,'400%']],value=>{
     const mark=marks[selected],b=mark?region(mark,c.width,c.height):null
     zoom=+value;hand.hidden=zoom===1
     if(kind==='pan'&&hand.hidden)kind='box'
     position();update()
     cover.scrollLeft=(b?b.x+b.w/2:.5)*viewport.offsetWidth-cover.clientWidth/2
     cover.scrollTop=(b?b.y+b.h/2:.5)*viewport.offsetHeight-cover.clientHeight/2
   })
   bar.append(pal,undo,redo,save,node('span','ws-spacer'),hand,zoomLevel)
   const choose=select('Selected note',[],val=>{selected=+val;update()})
   const note=node('input','ws-note')
   note.id='markNote';note.maxLength=320;note.placeholder='What should change here?';note.setAttribute('aria-label','Note on selection')
   note.oninput=()=>{if(marks[selected])marks[selected].note=note.value}
   const remove=button('Remove note and mark',()=>{remember();marks.splice(selected,1);selected=Math.max(0,selected-1);update()},'close',true)
   notes.append(choose,note,remove)
   const retake=button('Retake',()=>take(),'reset',true)
   const screen=button('Capture tab',()=>take('tab'),'capture')
   screen.title='Capture the visible preview from this Work tab. Exact tab pixels include all visible private details.'
   screen.hidden=!A.frame||!!A.managed||!window.CropTarget||!navigator.mediaDevices?.getDisplayMedia
   const textOnly=button('Text only',()=>apply(false))
   const attach=button('Add to prompt',()=>apply(true),'next')
   attach.classList.add('ws-primary');attach.id='addMarkup'
   actions.append(retake,screen,node('span','ws-spacer'),textOnly,attach)
   body.append(bar,notes,notice,actions)
   function position(){
     cover.style.bottom=v.dock.offsetHeight+'px'
     if(!shot)return
     const k=zoom*Math.min((cover.clientWidth-12)/c.width,(cover.clientHeight-12)/c.height)
     c.style.width=Math.max(1,c.width*k)+'px';c.style.height=Math.max(1,c.height*k)+'px'
   }
   const resize=new ResizeObserver(position);resize.observe(v.dock);resize.observe(cover)
   function display(){
     paint(c,shot.image,marks)
     const m=marks[selected]
     if(kind!=='move'||m?.kind!=='box')return
     const b=region(m,c.width,c.height),g=c.getContext('2d')
     const unit=clamp(c.width/(c.clientWidth||c.width),.45,5)
     g.save();g.fillStyle='#fff';g.strokeStyle='#182431';g.lineWidth=1.5*unit
     for(const x of [b.x,b.x+b.w])for(const y of [b.y,b.y+b.h]){
       g.beginPath();g.arc(x*c.width,y*c.height,4.2*unit,0,Math.PI*2);g.fill();g.stroke()
     }
     g.restore()
   }
   function buttons(){
     const ok=!!(shot&&marks.length&&!drawing&&!gesture),s=work.info()
     textOnly.disabled=!ok
     attach.disabled=!ok||s.busy||!s.vision||s.room<2
     attach.title=s.busy?'Pi is busy. Attach when idle or use Text only to steer.':!s.vision?'Enable native vision to send images.':
       s.room<2?'Free two attachment slots.':'Add marked overview and clean crop'+(marks.length>1?'s':'')+' to your prompt'
     if(ok){
       const r=region(marks[selected],shot.w,shot.h)
       const hint=kind==='pan'?'Drag to pan. Choose a drawing tool to keep marking.':kind==='move'?'Drag to move · Drag a box corner to resize · Arrow keys to nudge.':attach.title
       notice.textContent=(shot.warning?shot.warning+' · ':'')+Math.round(r.w*shot.w)+' × '+Math.round(r.h*shot.h)+' px · '+hint
     }
   }
   function update(){
     for(const [key,b] of tabs)b.setAttribute('aria-pressed',String(kind===key))
     choose.replaceChildren(...marks.map((m,i)=>new Option('#'+(i+1)+' '+kinds[m.kind],i)))
     choose.value=selected;note.value=marks[selected]?.note||''
     notes.hidden=!marks.length;undo.disabled=!past.length;redo.disabled=!future.length;save.disabled=!shot
     if(kind==='move'&&marks[selected])pal.value=color=marks[selected].color
     c.style.cursor=kind==='pan'?'grab':kind==='move'?'move':'crosshair'
     if(shot){
       display()
       title.textContent=shot.kind+' · '+shot.w+' × '+shot.h
       if(!marks.length)notice.textContent=shot.warning||'Mark up the frozen view. Up to 12 notes. Ctrl + Z to undo.'
     }
     buttons()
   }
   async function take(method){
     if(marks.length&&!confirm('Clear these marks and capture a new frame?'))return
     const seq=++turn
     title.textContent='Capturing…';retake.disabled=screen.disabled=true
     if(method==='tab')cover.style.visibility='hidden'
     try{
       const fresh=options.shot&&!method?options.shot:await A.capture(method)
       if(signal.aborted||seq!==turn)return
       shot=fresh;marks=[];selected=0;drawing=gesture=null;past.length=future.length=0
       zoom=1;zoomLevel.value='1';hand.hidden=true
       if(kind==='pan')kind='box'
       c.width=shot.image.width;c.height=shot.image.height;c.hidden=false
       update();position()
     }catch(e){
       title.textContent='Capture unavailable'
       notice.textContent=screen.hidden?'Reload the preview to try again.':'Try Capture tab for the exact frame.'
       throw e
     }finally{cover.style.visibility='';retake.disabled=screen.disabled=false}
   }
   const point=e=>{
     const b=c.getBoundingClientRect()
     return [clamp((e.clientX-b.left)/b.width,0,1),clamp((e.clientY-b.top)/b.height,0,1)]
   }
   function identify(mark){
     const key=mark.points
     delete mark.hints
     if(!A.interactive()||A.bounds()?.w!==shot.w||A.bounds()?.h!==shot.h)return
     mark.pending=A.send('regions',{boxes:[region(mark,c.width,c.height)]},1200).then(values=>{
       if(mark.points===key&&Array.isArray(values?.[0]))mark.hints=values[0].slice(0,3).map(x=>A.clean(x,90)).filter(Boolean)
     }).catch(()=>{})
   }
   function translate(points,x,y){
     const xs=points.map(p=>p[0]),ys=points.map(p=>p[1])
     x=clamp(x,-Math.min(...xs),1-Math.max(...xs));y=clamp(y,-Math.min(...ys),1-Math.max(...ys))
     return points.map(([u,v])=>[u+x,v+y])
   }
   function hit(x,y){
     let best=null
     const sx=14/Math.max(c.clientWidth,1),sy=14/Math.max(c.clientHeight,1)
     for(let i=marks.length-1;i>=0;i--){
       const m=marks[i],b=region(m,c.width,c.height)
       if(m.kind==='box'){
         for(const [u,v] of [[0,0],[0,1],[1,0],[1,1]]){
           if(Math.abs(x-(b.x+b.w*u))<=sx&&Math.abs(y-(b.y+b.h*v))<=sy)
             return {index:i,anchor:[b.x+b.w*(1-u),b.y+b.h*(1-v)]}
         }
       }
       if(x>=b.x-sx&&x<=b.x+b.w+sx&&y>=b.y-sy&&y<=b.y+b.h+sy&&(!best||b.w*b.h<best.area))best={index:i,area:b.w*b.h}
     }
     return best
   }
   c.onpointerdown=e=>{
     if(drawing||gesture||scrolling||submitting)return
     if(zoom>1&&(e.button===1||kind==='pan'&&e.button===0)){
       e.preventDefault();c.setPointerCapture(e.pointerId)
       scrolling={id:e.pointerId,x:e.clientX+cover.scrollLeft,y:e.clientY+cover.scrollTop}
       c.style.cursor='grabbing'
       return
     }
     if(e.button!==0)return
     c.focus({preventScroll:true})
     if(kind==='move'){
       const [x,y]=point(e),found=hit(x,y)
       if(!found)return
       selected=found.index;update()
       gesture={points:marks[selected].points,anchor:found.anchor,x,y,pointer:e.pointerId}
       c.setPointerCapture(e.pointerId)
       return
     }
     if(marks.length>=12)return toast('Up to 12 marks per prompt.')
     c.setPointerCapture(e.pointerId)
     drawing={kind,color,note:'',points:[point(e)],pointer:e.pointerId}
     paint(c,shot.image,[...marks,drawing])
   }
   c.onpointermove=e=>{
     if(scrolling?.id===e.pointerId){
       cover.scrollLeft=scrolling.x-e.clientX;cover.scrollTop=scrolling.y-e.clientY;return
     }
     if(gesture&&e.pointerId===gesture.pointer){
       const [x,y]=point(e),g=gesture
       if(!g.started&&(x!==g.x||y!==g.y)){remember();g.started=true}
       if(!g.started)return
       marks[selected].points=g.anchor?[g.anchor,[x,y]]:translate(g.points,x-g.x,y-g.y)
       display();return
     }
     if(!drawing||drawing.pointer!==e.pointerId||drawing.kind==='pin')return
     if(['brush','lasso'].includes(drawing.kind)){
       if(drawing.points.length<1200)drawing.points.push(point(e))
     }else drawing.points[1]=point(e)
     paint(c,shot.image,[...marks,drawing])
   }
   c.onpointerup=e=>{
     if(scrolling?.id===e.pointerId){scrolling=null;update();return}
     if(gesture?.pointer===e.pointerId){
       c.onpointermove(e)
       if(gesture.started)identify(marks[selected])
       gesture=null;update();return
     }
     if(!drawing||drawing.pointer!==e.pointerId)return
     c.onpointermove(e)
     const box=region(drawing,c.width,c.height)
     if(drawing.points.length<2||(box.w*c.width<=3&&box.h*c.height<=3))drawing.kind='pin'
     const mark=drawing
     remember()
     marks.push(mark);drawing=null;selected=marks.length-1;update()
     identify(mark)
   }
   c.onpointercancel=()=>{
     if(gesture?.started){marks[selected].points=gesture.points;past.pop()}
     scrolling=gesture=drawing=null;update()
   }
   v.listen(document,'keydown',e=>{
     if(!v.live()||!v.dock.contains(e.target)&&!cover.contains(e.target)||e.target.matches('input,textarea,select'))return
     if((e.ctrlKey||e.metaKey)&&['z','y'].includes(e.key.toLowerCase())){
       e.preventDefault();(e.shiftKey||e.key.toLowerCase()==='y'?redo:undo).click()
     }
     if(e.target===c&&shot&&!drawing&&!gesture&&!scrolling&&!submitting){
       if(e.key===' '){
         e.preventDefault()
         if(e.repeat)return
         if(marks.length>=12)return toast('Up to 12 marks per prompt.')
         const b=cover.getBoundingClientRect(),[x,y]=point({clientX:b.left+b.width/2,clientY:b.top+b.height/2})
         const pin=kind==='pin',cx=clamp(x,.14,.86),cy=clamp(y,.14,.86)
         const mark={color,kind:pin?'pin':'box',note:'',points:pin?[[x,y]]:[[cx-.14,cy-.14],[cx+.14,cy+.14]]}
         remember();marks.push(mark);selected=marks.length-1;kind='move'
         identify(mark);update();return
       }
       if(!marks.length)return
       if(e.key==='Delete'){e.preventDefault();remove.click();return}
       if(e.key==='Enter'){e.preventDefault();note.focus();return}
       if(['+','=','-'].includes(e.key)&&marks[selected].kind==='box'){
         e.preventDefault();if(!e.repeat)remember()
         const m=marks[selected],b=region(m,shot.w,shot.h),x=b.x+b.w/2,y=b.y+b.h/2
         const k=e.key==='-' ? .9 : 1.1,w=clamp(b.w*k/2,.005,.5),h=clamp(b.h*k/2,.005,.5)
         const u=clamp(x,w,1-w),v=clamp(y,h,1-h)
         m.points=[[u-w,v-h],[u+w,v+h]]
         identify(m);update();return
       }
       const key=['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].indexOf(e.key)
       if(key<0)return
       e.preventDefault();if(!e.repeat)remember()
       const mark=marks[selected],dist=(e.shiftKey?10:1)*(key%2?1:-1)
       mark.points=translate(mark.points,key<2?dist/shot.w:0,key>=2?dist/shot.h:0)
       identify(mark);update()
     }
   })
   let submitting=false
   async function apply(images){
     if(submitting)return
     if(!shot||!marks.length||drawing||gesture||shot.path!==A.path)throw Error('Mark a region first.')
     const at=turn,chosen=marks.slice()
     submitting=true
     try{await Promise.all(chosen.map(m=>m.pending))}finally{submitting=false}
     if(signal.aborted||at!==turn||chosen.length!==marks.length||chosen.some((m,i)=>m!==marks[i]))return
     const boxes=marks.map(m=>region(m,shot.w,shot.h))
     const details=marks.map((m,i)=>{
       const b=boxes[i],coords=[b.x*shot.w,b.y*shot.h,b.w*shot.w,b.h*shot.h].map(Math.round)
       const points=m.kind==='arrow'?' from '+m.points.map(([x,y])=>Math.round(x*shot.w)+','+Math.round(y*shot.h)).join(' to '):''
       return '#'+(i+1)+' '+m.kind+' xywh '+coords.join(',')+points+(m.hints?.length?' near '+m.hints.join(', '):'')+(m.note?' — '+m.note:'')
     })
     const parts=images?A.items([['marked-view',exportImage()],['detail-crops',contactSheet(boxes.map(b=>crop(shot.image,b)))] ]):[]
     A.prompt([shot.kind+' '+shot.w+' × '+shot.h,(shot.y||shot.x)?'scroll '+shot.x+','+shot.y:'',
       images?'Marked overview and clean crops attached':'Coordinates in viewport pixels',...details].filter(Boolean).join('\n'),parts)
   }
   const timer=setInterval(buttons,750)
   v.onExit(()=>{clearInterval(timer);resize.disconnect()})
   update();await take()
 }})
})()
