// Only the sandboxed renderer imports diagram, mesh and shader assets.
;(()=>{
 const root=new URL('./',location.href)
 const safe=url=>{
   const u=new URL(url,root)
   if(!['blob:','data:'].includes(u.protocol)&&
      (u.origin!==root.origin||!u.pathname.startsWith(root.pathname)||u.username||u.password))throw Error('Only local model resources are supported.')
   return u.href
 }
 const el=id=>document.getElementById(id),scene=el('scene'),badge=el('badge')
 function fail(e){
   const message=String(e?.message||e).slice(0,2000)
   badge.textContent=''
   const output=el('error');output.hidden=false;output.textContent=message
   parent.postMessage({warpPreview:'issue',detail:message.slice(0,200)},'*')
 }
 const load=key=>new Promise((ok,fail)=>{
   const script=document.createElement('script')
   script.onload=()=>ok();script.onerror=()=>fail(Error('Local viewer bundle unavailable.'))
   script.src='/studio-assets/'+key+'.js'
   document.head.append(script)
 })
 const V=window.warpViewer={scene,badge,fail,load,safe}
 let used=false
 addEventListener('message',async e=>{
   if(used||e.source!==parent||e.origin!==location.origin||e.data?.warpViewer!=='open')return
   used=true
   try{
     const {path,type,source}=e.data
     const ext=path.split('.').at(-1).toLowerCase()
     const url=safe(path.split('/').map(encodeURIComponent).join('/'))
     if(type==='diagram')await V.diagram(ext,source)
     else if(type==='shader')await V.shader(source)
     else if(['model','mesh'].includes(type))await V.model(ext,url,source)
     else throw Error('Unsupported format')
     document.body.dataset.ready=type
     window.__warpFrame.emit('viewer',badge.textContent)
   }catch(err){fail(err)}
 })
 V.diagram=async(ext,source)=>{
   if(!source.trim()||source.length>160000)throw Error('Use a diagram with 1 to 160,000 characters.')
   document.body.className='paper'
   let svg
   if(['dot','gv'].includes(ext)){
     await load('graph')
     const viz=await window.loadViz()
     svg=viz.renderString(source,{format:'svg',engine:'dot'})
   }else{
     await load('mermaid')
     // Keep all diagram output out of Work's DOM. Disable embedded HTML and interaction.
     mermaid.initialize({startOnLoad:false,securityLevel:'strict',theme:'neutral',htmlLabels:false,
       flowchart:{htmlLabels:false},maxEdges:700,maxTextSize:160000})
     svg=(await mermaid.render('localDiagram',source)).svg
   }
   const doc=new DOMParser().parseFromString(svg,'image/svg+xml'),tree=doc.documentElement
   if(tree.localName!=='svg'||doc.querySelector('parsererror'))throw Error('The diagram could not be rendered.')
   tree.removeAttribute('style')
   tree.setAttribute('width','100%');tree.setAttribute('height','100%')
   const img=new Image();img.alt='Diagram'
   img.src='data:image/svg+xml;charset=UTF-8,'+encodeURIComponent(new XMLSerializer().serializeToString(tree))
   await img.decode()
   badge.textContent='';scene.append(img)
 }
})()
