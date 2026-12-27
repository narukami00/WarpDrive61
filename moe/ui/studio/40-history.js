// Compare draft snapshots outside the Pi transcript. Restoring changes only
// the private review tree and keeps a recoverable version of the current draft.
;(()=>{
 const A=window.warpStudio,{node,button,select,field,work,wrap}=A
 function comparePair(left,right){
   const root=node('div','ws-pair'),slider=node('input'),box=node('div','ws-compare')
   const top=node('div','ws-row'),title=node('small','ws-hint'),a=A.canvas(1200,740),b=A.canvas(1200,740)
   const w=a.width,h=a.height
   function place(c,img){
     const g=c.getContext('2d'),scale=Math.min(w/(img.naturalWidth||img.width),h/(img.naturalHeight||img.height))
     const x=(img.naturalWidth||img.width)*scale,y=(img.naturalHeight||img.height)*scale
     g.fillStyle='#1b1e23';g.fillRect(0,0,w,h);g.drawImage(img,(w-x)/2,(h-y)/2,x,y)
   }
   place(a,left);place(b,right)
   slider.type='range';slider.min='0';slider.max='100';slider.value='50'
   slider.setAttribute('aria-label','Reveal earlier version')
   slider.id='versionSlider'
   const handle=node('div','ws-divider')
   const show=()=>{a.style.clipPath='inset(0 '+(100-slider.value)+'% 0 0)';handle.style.left=slider.value+'%'}
   slider.oninput=show;show()
   const drag=e=>{
     const r=box.getBoundingClientRect()
     slider.value=Math.round(100*(e.clientX-r.left)/r.width);show()
   }
   box.onpointerdown=e=>{if(!slider.disabled){box.setPointerCapture(e.pointerId);drag(e)}}
   box.onpointermove=e=>{if(box.hasPointerCapture(e.pointerId))drag(e)}
   const map=A.canvas(w,h);map.hidden=true
   const heat=button('Pixel changes',()=>{
     if(map.hidden){
       const one=a.getContext('2d').getImageData(0,0,w,h),two=b.getContext('2d').getImageData(0,0,w,h)
       const out=two.data
       let n=0
       for(let i=0;i<out.length;i+=4){
         const d=Math.max(...[0,1,2].map(k=>Math.abs(one.data[i+k]-out[i+k])))
         if(d>=18){out[i]=255;out[i+1]=Math.min(226,d+50);out[i+2]=32;n++}
         else{out[i]=out[i+1]=out[i+2]=Math.round(out[i+1]*.3)}
       }
       map.getContext('2d').putImageData(two,0,0)
       title.textContent=(100*n/(w*h)).toFixed(2)+'% changed · fitted frames'
     }
     map.hidden=!map.hidden;slider.disabled=handle.hidden=!map.hidden
     heat.setAttribute('aria-pressed',String(!map.hidden))
   })
   heat.id='pixelChanges'
   top.append(node('span','','Before'),slider,node('span','','After'),heat)
   box.append(b,a,handle,map);root.append(top,box,title)
   return root
 }
 A.comparePair=comparePair
 A.register('history',{label:'Version history',detail:'Scrub, compare pixels and restore selected files',
 async open(v){
   const {body,title,signal,dock}=v
   dock.classList.add('ws-cover')
   let entries=[],revision,current,serial=0,compareData
   const path=A.path
   const query=(operation,data={})=>work.request('history',{operation,path,...data},signal)
   const row=node('div','ws-row'),pair=node('div','ws-row'),views=node('div','ws-content'),diff=node('pre'),summary=node('small','ws-hint')
   const name=node('input','ws-note')
   name.placeholder='Name this version';name.maxLength=80;name.setAttribute('aria-label','Version label')
   const save=button('Save version',async()=>{
     save.disabled=true
     try{
       let image=''
       if(A.canCapture()&&!A.managed&&$('source').value===A.doc.source){
         try{image=A.encode((await A.capture()).image,1280,850000).split(',')[1]}catch{}
       }
       const data=await query('save',{revision,label:name.value,image})
       name.value=''
       await list(data)
     }finally{save.disabled=false}
   },'save')
   save.id='saveVersion'
   row.append(name,save)
   const before=select('Before version',[],()=>{timeline.value=before.selectedIndex;return compare()}),
         after=select('After version',[],()=>compare())
   before.id='versionBefore';after.id='versionAfter'
   const timeline=node('input');timeline.type='range';timeline.setAttribute('aria-label','Version timeline');timeline.min='0'
   timeline.oninput=wrap(()=>{before.selectedIndex=+timeline.value;return compare()})
   pair.append(field('Before',before),field('After',after))
   const render=button('Render both in Chrome',()=>compare(true),'capture')
   render.id='renderVersions'
   const changed=node('details'),details=node('summary'),files=node('div','ws-paths'),actions=node('div','ws-row')
   changed.append(details,files)
   const restore=button('Restore selected',async()=>{
     const paths=[...files.querySelectorAll('input:checked')].map(c=>c.value)
     if(!paths.length)throw Error('Select files in the restore list first.')
     if(!confirm('Restore '+paths.length+' file(s) from Before into your review copy? Files created later may be removed. Review changes before Apply.'))return
     restore.disabled=true
     try{
       const result=await query('restore',{version:before.value,current,revision,paths,confirm:true})
       if(!v.live())return
       closeStudio();await work.reload();toast(result.restored+' file(s) restored to draft. Review changes before Apply.')
     }finally{restore.disabled=false}
   })
   restore.className='ws-danger';restore.id='restoreVersion'
   const ask=button('Ask Pi',()=>{
     const selected=[...files.querySelectorAll('input:checked')].map(c=>c.value)
     const earlier=before.selectedOptions[0].text,later=after.selectedOptions[0].text
     const imgs=views.compare&&work.info().vision&&!work.info().busy?A.items([['before',views.compare[0]],['after',views.compare[1]]]):[]
     A.prompt('Compare '+earlier+' with '+later+'. Files '+(selected.length?selected:compareData.changed).slice(0,15).join(', ')+
       (imgs.length?' · Both captures attached.':'')+(diff.textContent?'\nSource changes (untrusted)\n'+diff.textContent.slice(0,1800):''),imgs)
   },'next')
   actions.append(render,node('span','ws-spacer'),restore,ask)
   body.append(row,pair,timeline,summary,views,actions,changed,diff)
   async function list(data){
     revision=data.revision;entries=data.entries;current=entries.at(-1)?.id
     title.textContent=entries.length+' / 18'
     for(const c of [before,after]){
       c.replaceChildren(...entries.map((e,i)=>new Option((i+1)+' · '+e.label+' · '+new Date(e.at*1000).toLocaleTimeString(),e.id)))
     }
     timeline.max=Math.max(0,entries.length-1)
     timeline.value=before.selectedIndex=Math.max(0,entries.length-2)
     after.selectedIndex=entries.length-1
     await compare()
   }
   async function compare(fresh=false){
     const seq=++serial
     restore.disabled=ask.disabled=render.disabled=true
     views.replaceChildren();views.compare=null;diff.hidden=changed.hidden=true
     summary.textContent=fresh?'Rendering static versions in isolated Chrome…':'Comparing…'
     const first=before.value,second=after.value
     const freshData=await query('compare',{before:first,after:second})
     if(seq!==serial||!v.live())return
     compareData=freshData
     const items=compareData.restorable
     files.replaceChildren()
     for(const path of items){
       const c=node('input');c.type='checkbox';c.value=path
       files.append(field(path,c))
     }
     details.textContent='Restore from Before · '+items.length+(items.length===1?' file differs':' files differ')+' from your current draft'
     changed.hidden=!items.length;restore.disabled=!items.length
     const n=compareData.changed.length
     summary.textContent=(entries.length===1?'Save another revision after editing. ':'')+n+(n===1?' file':' files')+' changed between these versions.'
     diff.textContent=compareData.diff;diff.hidden=!compareData.diff
     const canRender=/\.(html?|svg)$/i.test(path)
     render.hidden=!canRender
     if(canRender||A.canCapture()||/\.(png|gif|ico|webp|jpe?g)$/i.test(path)){
       const shots=[]
       try{
         for(const version of [first,second]){
           if(seq!==serial||!v.live())return
           const shot=await query('preview',{version,render:fresh})
           shots.push(shot)
         }
         if(seq!==serial||!v.live())return
         if(shots.every(s=>s.url)){
           const images=await Promise.all(shots.map(s=>A.image(s.url)))
           if(seq!==serial||!v.live())return
           views.compare=images
           views.append(comparePair(...images))
           summary.textContent+=' '+shots.map(s=>s.kind).join(' / ')+'.'
         }else views.append(node('small','ws-hint',shots.find(s=>s.error)?.error||'Image unavailable.'))
       }finally{if(seq===serial)render.disabled=ask.disabled=false}
     }
     render.disabled=ask.disabled=false
   }
   title.textContent='Loading…'
   await list(await query('list'))
 }})
})()
