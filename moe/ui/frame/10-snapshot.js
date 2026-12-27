// Freeze the actual DOM and drawing surfaces in this frame. Only pixels
// cross to the Work window. Complex GPU effects may need a native tab capture.
;(()=>{
 const F=window.__warpFrame
 const skip=new Set(['SCRIPT','STYLE','NOSCRIPT','LINK','BASE','META','IFRAME','OBJECT','EMBED','TEMPLATE','SOURCE','TRACK'])
 function toURL(blob){
   return new Promise((ok,fail)=>{
     const r=new FileReader()
     r.onload=()=>ok(r.result);r.onerror=()=>fail(Error('Unreadable image'));r.readAsDataURL(blob)
   })
 }
 function imageURL(value,cache){
   try{
     const url=new URL(value,location.href)
     if(url.protocol==='data:'&&url.href.startsWith('data:image/'))return Promise.resolve(url.href)
     if(url.origin!==location.origin||!url.pathname.startsWith(location.pathname.split('/').slice(0,3).join('/')+'/'))return Promise.resolve('')
     if(!cache.has(url.href)&&cache.size<48)cache.set(url.href,
       fetch(url,{credentials:'omit',signal:AbortSignal.timeout(2200)}).then(r=>r.ok?r.blob():null)
        .then(b=>b&&b.size<5000000&&b.type.startsWith('image/')?toURL(b):'').catch(()=>''))
     return cache.get(url.href)||Promise.resolve('')
   }catch{return Promise.resolve('')}
 }
 function canvasFor(w,h){
   const c=document.createElement('canvas')
   const k=Math.min(1,1920/Math.max(w,h))
   c.width=Math.max(1,Math.round(w*k));c.height=Math.max(1,Math.round(h*k))
   return c
 }
 const blobOf=c=>new Promise((ok,fail)=>c.toBlob(blob=>blob?ok(blob):fail(Error('Could not encode preview')),'image/png'))
 const ns='http://www.w3.org/1999/xhtml'
 function visual(e){
   const dest=canvasFor(e.videoWidth||e.width,e.videoHeight||e.height)
   const ctx=dest.getContext('2d')
   ctx.drawImage(e,0,0,dest.width,dest.height)
   return dest.toDataURL()
 }
 function styleCopy(from,to,cache,jobs,style=getComputedStyle(from)){
   for(const k of style){
     if(k.startsWith('-')||/^(animation|transition|scrollbar|scroll-|overscroll|caret-|cursor|will-change|pointer-events|speak|touch-action|view-transition)/.test(k))continue
     const value=style.getPropertyValue(k)
     if(value.includes('url(')){
       const match=/^url\(["']?([^"')]+)["']?\)$/.exec(value)
       if(match&&match[1].startsWith('#'))to.style.setProperty(k,value)
       else if(match)jobs.push(imageURL(match[1],cache).then(v=>{if(v)to.style.setProperty(k,'url("'+v+'")')}))
     }else to.style.setProperty(k,value)
   }
   to.style.setProperty('animation','none')
   to.style.setProperty('transition','none')
 }
 function drawTree(redactFields){
   const jobs=[],cache=new Map(),warnings=new Set()
   const copyDoc=document.implementation.createHTMLDocument('')
   let nodes=0
   function generated(src,target,which){
     if(src.namespaceURI!==ns||src===document.documentElement)return
     const style=getComputedStyle(src,which)
     if(style.content==='none'||style.content==='normal'||style.display==='none')return
     const el=copyDoc.createElement('span')
     if(!style.content.startsWith('"')){warnings.add('Some generated content needs tab capture');return}
     try{el.textContent=JSON.parse(style.content)}catch{el.textContent=style.content.slice(1,-1)}
     styleCopy(src,el,cache,jobs,style)
     el.style.removeProperty('content');target.append(el)
   }
   // SVG foreignObject has no access to the live scroll offsets. Reproduce
   // the current paint position without scrolling or mutating the project.
   function align(src,target,sx,sy){
     const style=target.style
     if(style.position==='fixed'&&!src.offsetParent){
       const left=src.offsetLeft+scrollX-(parseFloat(style.marginLeft)||0)
       const top=src.offsetTop+scrollY-(parseFloat(style.marginTop)||0)
       style.inset='auto';style.left=left+'px';style.top=top+'px'
       return
     }
     if(style.position==='sticky')return
     if(sx||sy)style.transform='translate('+(-sx)+'px,'+(-sy)+'px) '+(style.transform==='none'?'':style.transform)
   }
   function pinned(src,target){
     // A serialized document cannot stick to a scrollport. Keep the original
     // flow slot, then paint this item at its observed viewport coordinates.
     const slot=copyDoc.createElement('div'),style=target.style,r=src.getBoundingClientRect()
     for(const k of ['display','order','grid-area','align-self','justify-self','margin','float','clear','vertical-align']){
       slot.style.setProperty(k,style.getPropertyValue(k))
     }
     slot.style.flex='none';slot.style.width=src.offsetWidth+'px';slot.style.height=src.offsetHeight+'px'
     style.position='fixed';style.margin='0';style.inset='auto'
     style.left=(r.left+scrollX)+'px';style.top=(r.top+scrollY)+'px'
     slot.append(target)
     return slot
   }
   function copy(src,sx=0,sy=0){
     if(src.nodeType===3){
       if((!sx&&!sy)||!src.nodeValue.trim())return copyDoc.createTextNode(src.nodeValue)
       const span=copyDoc.createElement('span')
       span.style.cssText='position:relative;left:'+(-sx)+'px;top:'+(-sy)+'px'
       span.textContent=src.nodeValue
       return span
     }
     if(src.nodeType!==1||skip.has(src.tagName.toUpperCase())||getComputedStyle(src).display==='none')return
     if(++nodes>2500)throw Error('Large page. Choose Capture tab for a pixel-accurate image.')
     const surface=['CANVAS','VIDEO'].includes(src.tagName)
     const target=copyDoc.createElementNS(src.namespaceURI||ns,surface?'img':src.localName)
     if(src.namespaceURI!==ns){
       for(const attr of src.attributes){
         const k=attr.name.toLowerCase()
         if(k.startsWith('on')||k==='style'||k==='xmlns'||k==='src'||(k.endsWith('href')&&!attr.value.startsWith('#')))continue
         try{target.setAttributeNS(attr.namespaceURI,attr.name,attr.value)}catch{}
       }
     }
     styleCopy(src,target,cache,jobs)
     if(src instanceof HTMLElement)align(src,target,sx,sy)
     if(src.id)target.id=src.id
     if(src.matches('[data-private]')||F.sensitive(src)&&src.matches('input,textarea,select,[contenteditable]')||
       redactFields&&src.matches('input:not([type=checkbox],[type=radio],[type=button],[type=submit],[type=reset]),textarea,select,[contenteditable]')){
       target.style.background='#777'
       target.style.color='transparent'
     }else if(surface){
       try{target.setAttribute('src',visual(F.held?.(src)||src))}
       catch{warnings.add('A drawing surface was unavailable')}
     }else if(src.tagName==='IMG'){
       jobs.push(imageURL(src.currentSrc||src.src,cache).then(v=>{
         if(v)target.setAttribute('src',v)
         else warnings.add('An image could not be copied')
       }))
     }else if(src.tagName==='INPUT'){
       target.setAttribute('type',src.type)
       target.setAttribute('value',src.value)
       if(src.checked)target.setAttribute('checked','')
     }else if(src.tagName==='TEXTAREA')target.textContent=src.value
     else{
       if(src.tagName==='OPTION'&&src.selected)target.setAttribute('selected','')
       generated(src,target,'::before')
       const dx=src===document.scrollingElement?0:src.scrollLeft,dy=src===document.scrollingElement?0:src.scrollTop
       for(const child of src.childNodes){const sub=copy(child,dx,dy);if(sub)target.append(sub)}
       generated(src,target,'::after')
     }
     return src instanceof HTMLElement&&target.style.position==='sticky'?pinned(src,target):target
   }
   const root=copy(document.documentElement)
   if(!root)throw Error('No visible page')
   // A transparent document root inherits the body's canvas background
   // in a browser. An SVG foreignObject has no such canvas propagation.
   const html=getComputedStyle(document.documentElement),body=document.body&&getComputedStyle(document.body)
   const backdrop=html.backgroundColor==='rgba(0, 0, 0, 0)'&&html.backgroundImage==='none'&&body?
     root.querySelector('body'):root
   const surface=copyDoc.createElement('div')
   surface.style.cssText='display:flow-root;min-width:100%;min-height:100%;'
   surface.append(root)
   function background(){
     if(!backdrop)return
     // Wait for local url(...) images to have been converted into data URLs.
     for(const k of [...backdrop.style]){
       if(k.startsWith('background-'))surface.style.setProperty(k,backdrop.style.getPropertyValue(k))
     }
     backdrop.style.background='none'
   }
   return {root:surface,jobs,warnings,background}
 }
 let busy=false
 F.on('capture',async({redactFields=false}={})=>{
   if(busy)throw Error('Another image is being captured')
   busy=true
   try{
     const w=innerWidth,h=innerHeight,x=scrollX,y=scrollY
     if(w<1||h<1)throw Error('Preview is hidden')
     const tree=await new Promise((ok,fail)=>F.raf(()=>{try{ok(drawTree(redactFields))}catch(e){fail(e)}}))
     await Promise.all(tree.jobs)
     tree.background()
     const markup=new XMLSerializer().serializeToString(tree.root)
     if(markup.length>22000000)throw Error('Page too detailed. Use Capture tab.')
     const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+w+'" height="'+h+'"><foreignObject x="'+(-x)+'" y="'+(-y)+'" width="'+Math.max(w,document.documentElement.scrollWidth)+'" height="'+Math.max(h,document.documentElement.scrollHeight)+'">'+markup+'</foreignObject></svg>'
     const image=new Image()
     image.src='data:image/svg+xml;charset=utf-8,'+encodeURIComponent(svg)
     await image.decode()
     const c=canvasFor(w,h),ctx=c.getContext('2d')
     ctx.fillStyle='white';ctx.fillRect(0,0,c.width,c.height)
     ctx.drawImage(image,0,0,c.width,c.height)
     return {blob:await blobOf(c),w,h,x,y,warning:[...tree.warnings].join('. ')}
   }finally{busy=false}
 })
})()
