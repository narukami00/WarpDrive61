// Visual CSS scratchpad. No changes reach project files until the user
// chooses to ask Pi and subsequently reviews its edits.
;(()=>{
 const A=window.warpStudio,{node,button,field,wrap,clamp,clean,work}=A
 const ranges=[
   ['font-size','Size',6,160,1],['font-weight','Weight',100,900,100],
   ['line-height','Line height',6,180,1],['letter-spacing','Tracking',-6,24,.5],
   ['padding','Padding',0,100,1],['margin','Margin',-80,120,1],['gap','Gap',0,120,1],
   ['border-radius','Radius',0,160,1],['opacity','Opacity',0,1,.01],
 ]
 const hex=s=>{
   const vals=String(s).match(/\d+/g)
   return vals?.length>=3?'#'+vals.slice(0,3).map(n=>clamp(+n,0,255).toString(16).padStart(2,'0')).join(''):'#000000'
 }
 A.register('inspect',{label:'Design inspector',detail:'Pick an element, adjust CSS and send your changes',available:a=>a.interactive(),collapse:true,
 async open(v){
   const {body,dock,title,layer,signal}=v
   let info=null,colorTarget='background-color',mode='',pending=null,hovering=false,last,drag,seq=0
   const cover=layer('ws-picking'),box=layer('ws-outline'),label=node('span')
   cover.id='designTarget';cover.hidden=true;box.hidden=true;box.append(label)
   const entry=node('div','ws-row'),details=node('div','ws-content'),tools=node('div','ws-row'),delta=node('pre')
   const pick=button('Pick',()=>selectMode(mode==='pick'?'':'pick'),'inspect')
   pick.id='pickStyle'
   const move=button('Move',()=>selectMode(mode==='move'?'':'move'),'pin')
   const undo=button('Undo',()=>reload('undoStyle'),'undo',true)
   const reset=button('Reset CSS',()=>reload('resetStyle'),'reset')
   const apply=button('Send design to prompt',ask,'next')
   apply.className='ws-primary';apply.id='useStyles'
   const guidance=node('small','ws-hint','Pick any element. These edits only affect this preview. Reload to discard.')
   const text=node('span','ws-spacer')
   entry.append(pick,move,undo,reset);tools.append(text,apply)
   body.append(entry,guidance,details,delta,tools)
   const nums=n=>Number.isFinite(+n)?Math.round(+n):0
   function light(data){
     const b=A.bounds(),r=data?.rect,s=A.stage.getBoundingClientRect()
     if(!r||!b){box.hidden=true;return}
     const x=b.width/b.w,y=b.height/b.h
     box.hidden=false
     Object.assign(box.style,{left:(b.left-s.left+nums(r.x)*x)+'px',top:(b.top-s.top+nums(r.y)*y)+'px',
       width:Math.max(1,nums(r.width)*x)+'px',height:Math.max(1,nums(r.height)*y)+'px'})
     label.textContent=clean(data.selector,45)+' · '+nums(r.width)+' × '+nums(r.height)
     label.style.top=nums(r.y)*y<25?'0':'-23px'
   }
   function selectMode(next){
     mode=next
     cover.hidden=!mode;dock.classList.toggle('ws-pick',!!mode)
     pick.setAttribute('aria-pressed',String(mode==='pick'));move.setAttribute('aria-pressed',String(mode==='move'))
     cover.style.cursor=mode==='move'?'move':'crosshair'
     if(!next){
       light(info?.selected)
       const r=info?.selected?.rect,b=A.bounds()
       dock.classList.toggle('ws-flip',!!(r&&b&&r.x+r.width/2>b.w*.56))
     }
   }
   function point(e){
     const r=A.bounds()
     return {x:Math.floor((e.clientX-r.left)*r.w/r.width),y:Math.floor((e.clientY-r.top)*r.h/r.height)}
   }
   async function hover(){
     if(hovering||!last||mode!=='pick')return
     const pt=last;last=null;hovering=true
     try{
       const hit=await A.send('inspect',pt)
       if(mode==='pick')light(hit)
     }finally{hovering=false;if(last&&!signal.aborted)requestAnimationFrame(wrap(hover))}
   }
   cover.onpointermove=wrap(e=>{
     if(mode==='pick'){last=point(e);return hover()}
     if(!drag||e.pointerId!==drag.id)return
     const pt=point(e)
     return set('translate',Math.round(drag.tx+pt.x-drag.x)+'px '+Math.round(drag.ty+pt.y-drag.y)+'px')
   })
   cover.onpointerdown=wrap(async e=>{
     if(mode==='pick'){
       const data=await A.send('inspect',{...point(e),lock:true})
       if(!v.live())return
       if(!data?.selected)throw Error('Choose a point inside the page.')
       info=data;selectMode('');render()
     }else if(mode==='move'&&info.selected){
       cover.setPointerCapture(e.pointerId)
       const [tx,ty]=info.selected.values.translate.split(' ').map(parseFloat)
       drag={...point(e),id:e.pointerId,tx:tx||0,ty:ty||0}
     }
   })
   cover.onpointerup=cover.onpointercancel=()=>{if(drag){drag=null;selectMode('')}}
   function summary(){
     if(!v.live())return
     const edits=Array.isArray(info?.changes)?info.changes.slice(0,30):[]
     const changes=edits.map(e=>{
       const declarations=Object.entries(e.changes||{}).slice(0,14).map(([k,v])=>clean(k,30)+': '+clean(v,50)).join('; ')
       return clean(e.selector,220)+' { '+declarations+' }'
     })
     delta.textContent=changes.join('\n');delta.hidden=!changes.length
     delta.id='cssChanges'
     apply.disabled=!changes.length||!!pending
     undo.disabled=!info?.undo;reset.disabled=!changes.length;move.disabled=!info?.selected
     text.textContent=changes.length?changes.length+' changed':''
     if(mode!=='pick')light(info?.selected)
     if(info?.selected)title.textContent=nums(info.selected.rect.width)+' × '+nums(info.selected.rect.height)
   }
   async function set(key,value){
     const turn=++seq
     pending=A.send('style',{key,value})
     apply.disabled=true
     try{
       const result=await pending
       if(turn!==seq||!v.live())return
       info=result
     }finally{if(turn===seq){pending=null;summary()}}
   }
   function render(){
     details.replaceChildren();summary()
     const el=info?.selected
     if(!el){title.textContent='Select';return}
     const styles=el.values
     title.textContent=nums(el.rect.width)+' × '+nums(el.rect.height)
     const sel=node('code','ws-selector',clean(el.selector,280))
     const measure=node('small','ws-hint',[clean(styles.display),clean(styles['font-family'],64),'Margin '+clean(el.margin?.join(' '),60),'Padding '+clean(el.padding?.join(' '),60)].join(' · '))
     details.append(sel,measure)
     if(el.styles?.length)details.append(node('small','ws-hint','Rules · '+el.styles.slice(-3).map(s=>clean(s)).join(' / ')))
     const colors=node('div','ws-row'),palette=node('div','ws-palette'),inputs=new Map()
     for(const [key,name] of [['color','Text'],['background-color','Fill'],['border-color','Border']]){
       const c=node('input');c.type='color';c.value=hex(styles[key]);c.title=clean(styles[key]);c.dataset.style=key
       c.onfocus=()=>{colorTarget=key;palette.title='Apply swatch to '+key}
       c.oninput=wrap(()=>set(key,c.value))
       const l=field(name,c)
       l.onpointerdown=()=>{colorTarget=key}
       inputs.set(key,c);colors.append(l)
     }
     const target=A.select('Swatch target',[['background-color','Fill'],['color','Text'],['border-color','Border']],k=>{colorTarget=k})
     target.value=colorTarget
     for(const [key,c] of inputs)c.addEventListener('focus',()=>{target.value=key})
     palette.append(target)
     A.send('palette').then(list=>{
       if(!v.live()||!Array.isArray(list))return
       for(const [value,n] of list.slice(0,12)){
         if(!/^#[\da-f]{6}$/i.test(value))continue
         const b=button('Use '+value+' · '+nums(n)+' occurrences',()=>{
           inputs.get(colorTarget).value=value
           return set(colorTarget,value)
         },null,true)
         b.style.background=value;palette.append(b)
       }
     }).catch(()=>{})
     details.append(colors,palette)
     const grid=node('div','ws-styleGrid')
     for(const [key,name,min,max,step] of ranges){
       const range=node('input'),out=node('output')
       range.type='range';range.min=min;range.max=max;range.step=step;range.dataset.style=key
       range.value=parseFloat(styles[key])||0
       const unit=['opacity','font-weight'].includes(key)?'':'px'
       out.textContent=clean(styles[key],16)
       range.oninput=wrap(()=>{out.textContent=range.value+unit;return set(key,range.value+unit)})
       const l=field(name,range);l.append(out);grid.append(l)
     }
     details.append(grid)
   }
   async function reload(action){
     ++seq;pending=null;info=await A.send(action)
     if(v.live()){selectMode('');render()}
   }
   async function ask(){
     if(pending)await pending
     if(!v.live()||!delta.textContent)return
     const vp=info.selected?.viewport||[]
     A.prompt('Implement these preview adjustments in the appropriate source styles. Verify responsiveness. View '+vp.map(nums).join(' × ')+'\n'+delta.textContent)
   }
   dock.classList.add('ws-side')
   const ro=new ResizeObserver(()=>{
     if(!v.live()||!info?.selected||mode==='pick')return
     A.send('describe').then(data=>{
       if(!v.live()||mode==='pick'||pending)return
       info=data;summary()
     }).catch(()=>{})
   });ro.observe(A.stage)
   v.onExit(()=>ro.disconnect())
   await reload('describe')
   if(v.live()&&!info?.selected)selectMode('pick')
 }})
})()
