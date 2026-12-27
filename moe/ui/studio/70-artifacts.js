// Draft formats. Executable content never enters the trusted document.
;(()=>{
 const A=window.warpStudio,{node,button,select,field,work,clean,clamp}=A
 const formats={
   pdf:'pdf',docx:'office',pptx:'office',tex:'latex',xlsx:'spreadsheet',drawio:'drawio',
   sqlite:'database',sqlite3:'database',db:'database',ipynb:'notebook',obj:'model',stl:'mesh',gltf:'model',glb:'mesh',
   frag:'shader',glsl:'shader',fs:'shader',mmd:'diagram',mermaid:'diagram',dot:'diagram',gv:'diagram',
   mp3:'audio',ogg:'audio',flac:'audio',wav:'audio',m4a:'audio',mp4:'video',webm:'video',ogv:'video',
   woff:'font',woff2:'font',otf:'font',ttf:'font',bin:'binary',
 }
 A.format=path=>{
   const extension=path.split('.').at(-1).toLowerCase()
   return Object.hasOwn(formats,extension)?formats[extension]:'code'
 }
 A.binary=type=>['audio','video','database','pdf','office','spreadsheet','mesh','binary','font'].includes(type)
 A.on((name,value)=>{
   if(name==='extension'&&value===true&&A.doc?.type==='html'){
     $('studioNote').textContent='MV3 simulation · In-memory extension APIs, no installed extension privileges.'
     A.doc.context=()=> 'Mock extension APIs'
   }
 })
 const render=A.renderers={}
 for(const type of ['diagram','shader','model','mesh']){
   render[type]=({el,doc,code,note})=>{
     const frame=node('iframe')
     frame.title='Local '+type+' viewer'
     frame.setAttribute('sandbox','allow-scripts')
     frame.referrerPolicy='no-referrer'
     frame.src='/preview/'+work.info().id+'/.viewer.html'
     frame.addEventListener('load',()=>{
       if(frame.isConnected)frame.contentWindow.postMessage({warpViewer:'open',type,path:doc.previewPath,source:code},'*')
     },{once:true})
     el.append(frame)
     note(type==='diagram'?'Offline diagram · Edit source to redraw.':type==='shader'?'Fragment sandbox · Edit source, then preview.':'Drag to orbit · Cameras and wireframe in Frame lab.')
   }
 }
 render.binary=({el,note})=>{
   el.append(node('p','ws-empty','Binary resource · Open its parent model or download this file.'))
   note('Binary resource')
 }
 render.font=async({el,doc,note,cleanup})=>{
   const face=new FontFace('DraftSpecimen'+Math.random().toString(16).slice(2),'url("'+doc.liveUrl+'")')
   await face.load()
   if(!el.isConnected)return
   document.fonts.add(face);cleanup(()=>document.fonts.delete(face))
   const range=node('input'),text=node('textarea')
   range.type='range';range.min=12;range.max=170;range.value=58;range.oninput=()=>{text.style.fontSize=range.value+'px'}
   text.value='Afternoon light.\n\nAa Bb Cc Dd Ee Ff Gg\nHh Ii Jj Kk Ll Mm Nn\nOo Pp Qq Rr Ss Tt Uu\nVv Ww Xx Yy Zz\n0123456789'
   text.spellcheck=false;text.style.fontFamily=face.family;text.setAttribute('aria-label','Font sample')
   range.oninput()
   el.append(field('Size',range),text);note('Type to try this font.')
 }
 render.pdf=async({el,doc,signal,note})=>renderPagedDoc({el,doc,signal,note,action:'pdf',kindLabel:'Page'})
 render.office=async({el,doc,signal,note})=>renderPagedDoc({el,doc,signal,note,action:'office',kindLabel:/\.pptx$/i.test(doc.previewPath)?'Slide':'Page'})
 render.latex=async({el,doc,signal,note})=>renderPagedDoc({el,doc,signal,note,action:'office',kindLabel:'Page'})
 async function renderPagedDoc({el,doc,signal,note,action,kindLabel}){
   let page=1,total=1,size=1200,busy=false
   const bar=node('div','ws-row'),img=node('img'),pageIn=node('input'),limit=node('span')
   pageIn.type='number';pageIn.value=1;pageIn.min=1;pageIn.setAttribute('aria-label',kindLabel+' number')
   pageIn.onchange=A.wrap(()=>show(+pageIn.value))
   const prev=button('Previous '+kindLabel.toLowerCase(),()=>show(page-1),null);prev.textContent='←'
   const next=button('Next '+kindLabel.toLowerCase(),()=>show(page+1));next.textContent='→'
   const detail=select('Raster quality',[[1200,'Standard'],[1800,'Detailed'],[800,'Quick']],n=>{size=+n;return show(page)})
   img.alt=kindLabel+' preview'
   bar.append(prev,pageIn,limit,next,node('span','ws-spacer'),detail)
   el.append(bar,img)
   async function show(index){
     if(busy)return
     busy=true;pageIn.disabled=detail.disabled=next.disabled=prev.disabled=true
     try{
       const out=await work.request(action,{path:doc.previewPath,page:clamp(Math.round(index||1),1,total),size},signal)
       const fresh=await A.image(out.image)
       if(signal.aborted)return
       page=out.page;total=out.total;pageIn.max=total
       limit.textContent='of '+total;img.src=fresh.src
       await img.decode()
       if(signal.aborted)return
       img.dataset.capture='page';A.updateTarget()
       const animNote=out.meta?.animatedSlides?` · ${out.meta.animatedSlides} animated`:''
       note(kindLabel+' '+page+' of '+total+animNote+' · Select Mark up to circle edits.')
       doc.context=()=> kindLabel+' '+page+' of '+total+animNote
     }finally{
       pageIn.value=page;pageIn.disabled=detail.disabled=busy=false;prev.disabled=page<=1;next.disabled=page>=total
     }
   }
   await show(1)
 }
 render.spreadsheet=async({el,doc,signal,note})=>{
   let serial=0
   async function show(sheet,offset=0){
     const seq=++serial
     const data=await work.request('spreadsheet',{path:doc.previewPath,sheet,offset},signal)
     if(signal.aborted||seq!==serial)return
     if(!data.sheets?.length){el.textContent='No worksheets found in this workbook.';return}
     const list=select('Worksheet',data.sheets.map(s=>[s,s]),s=>show(s,0))
     list.value=data.sheet
     const bar=node('div','ws-row'),rows=data.rows.length,lo=rows?offset+1:0,hi=offset+rows
     const prev=button('Previous rows',()=>show(data.sheet,Math.max(0,offset-100)))
     const next=button('Next rows',()=>show(data.sheet,offset+100))
     prev.disabled=!offset;next.disabled=!data.more
     const fCount=Object.keys(data.formulas||{}).length
     bar.append(list,node('span','ws-hint',`${lo}–${hi} of ${data.totalRows}`+(fCount?` · ${fCount} formulas`:'')),node('span','ws-spacer'),prev,next)
     const body=grid(data.columns||[],data.rows||[],()=>{}, -1, false)
     el.replaceChildren(bar,body)
     doc.context=()=> `Workbook sheet ${clean(data.sheet)} rows ${lo}–${hi}`+(fCount?` (${fCount} formulas)`:'')
     note(`Read-only Excel preview · ${data.sheets.length} sheet(s)`+(fCount?` · ${fCount} live formulas`:''))
   }
   await show()
 }
 render.drawio=async({el,doc,signal,note})=>{
   let page=0,total=1
   const bar=node('div','ws-row'),wrap=node('div','ws-drawioWrap'),sel=select('Diagram page',[],v=>show(+v))
   bar.append(sel)
   el.append(bar,wrap)
   async function show(idx){
     const out=await work.request('drawio',{path:doc.previewPath,page:idx},signal)
     if(signal.aborted)return
     page=out.page||0;total=out.total||1
     sel.replaceChildren()
     for(const [i,name] of (out.pages||['Page 1']).entries())sel.add(new Option(name,String(i)))
     sel.value=String(page);bar.hidden=total<=1
     const parsed=new DOMParser().parseFromString(out.svg||'<svg xmlns="http://www.w3.org/2000/svg"></svg>','image/svg+xml')
     const svgEl=parsed.documentElement
     svgEl.style.maxWidth='100%';svgEl.style.height='auto'
     wrap.replaceChildren(svgEl)
     note(`Draw.io diagram · ${out.nodeCount||0} nodes, ${out.edgeCount||0} edges`)
     doc.context=()=> `Draw.io page ${page+1} of ${total} (${out.nodeCount||0} nodes)`
   }
   await show(0)
 }
 function grid(cols,rows,sort,order,desc){
   const scroll=node('div','ws-gridWrap'),table=node('table'),tr=node('tr'),thead=node('thead'),tbody=node('tbody')
   for(const [i,col] of cols.entries()){
     const th=node('th'),text=String(col??'')
     const b=button(text||'Column '+(i+1),()=>sort(i))
     if(i===order){
       th.setAttribute('aria-sort',desc?'descending':'ascending')
       b.append(document.createTextNode(desc?' ↓':' ↑'))
     }
     th.append(b);tr.append(th)
   }
   thead.append(tr)
   for(const row of rows){
     const r=node('tr')
     for(let i=0;i<cols.length;i++){
       const raw=row[i],text=String(raw??'NULL').slice(0,1000)
       const cell=node('td',raw==null?'ws-null':'',text)
       cell.title=text;r.append(cell)
     }
     tbody.append(r)
   }
   table.append(thead,tbody);scroll.append(table)
   return scroll
 }
 A.grid=grid
 render.database=async({el,doc,signal,note})=>{
   let serial=0
   async function show(table,offset=0,order,descending=false){
     const seq=++serial
     const data=await work.request('database',{path:doc.previewPath,table,offset,order,descending},signal)
     if(signal.aborted||seq!==serial)return
     if(!data.tables.length){el.textContent='No ordinary SQLite tables in this snapshot.';return}
     const list=select('Database table',data.tables.map(t=>[t,t]),t=>show(t))
     list.value=data.table
     const bar=node('div','ws-row'),rows=data.rows.length,lo=rows?offset+1:0,hi=offset+rows
     const prev=button('Previous rows',()=>show(data.table,offset-50,order,descending))
     const next=button('Next rows',()=>show(data.table,offset+50,order,descending))
     prev.disabled=!offset;next.disabled=!data.more
     bar.append(list,node('span','ws-hint',lo+'–'+hi),node('span','ws-spacer'),prev,next)
     const body=grid(data.columns,data.rows,i=>show(data.table,0,data.columns[i],order===data.columns[i]&&!descending),data.columns.indexOf(order),descending)
     el.replaceChildren(bar,body)
     doc.context=()=> 'Read-only snapshot · '+clean(data.table)+' rows '+lo+'–'+hi+(order?' ordered by '+clean(order)+(descending?' desc':' asc'):'')
     note('Read-only SQLite snapshot · 32 columns and 256 characters per cell. No live journal.')
   }
   await show()
 }
 A.renderArtifact=(doc,code,stage)=>{
   const {type}=doc
   if(!Object.hasOwn(render,type))return false
   const viewer=['model','mesh','shader','diagram'].includes(type)
   const el=viewer?stage:node('section','ws-file ws-'+type)
   if(!viewer)stage.append(el)
   const controller=new AbortController(),{signal}=controller
   const cleanup=fn=>signal.addEventListener('abort',fn,{once:true})
   doc.clearViewer=()=>{controller.abort();delete doc.clearViewer;delete doc.context}
   const note=s=>{if(!signal.aborted)$('studioNote').textContent=s}
   note('Opening local preview…')
   Promise.resolve().then(()=>{if(!signal.aborted)return render[type]({el,code,doc,signal,note,cleanup})})
    .catch(e=>{if(!signal.aborted){
       const message=clean(e?.message||'Preview unavailable',350)
       el.replaceChildren(node('p','ws-empty',message));note(message);A.report(message)
    }})
   return true
 }
})()
