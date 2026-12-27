// Sort and explore delimited files and JSON arrays without executing any source.
;(()=>{
 const A=window.warpStudio,{node,button,select,field,grid,clean}=A
 function text(x){return typeof x==='object'&&x!==null?JSON.stringify(x).slice(0,500):String(x??'')}
 for(const type of ['csv','tsv','json'])A.renderers[type]=({el,doc,note,code})=>{
   let cols,rows,limit=10000
   let data,fieldName=''
   if(type==='json'){
     data=JSON.parse(code)
     if(!Array.isArray(data)&&data&&typeof data==='object'){
       const key=Object.keys(data).find(k=>Array.isArray(data[k])&&data[k].length)
       if(key){fieldName=key;data=data[key]}
     }
     if(!Array.isArray(data)||!data.length){
       el.append(node('pre','',JSON.stringify(data,null,2)));note('JSON document')
       return
     }
     data=data.slice(0,limit+1)
     const keys=new Set()
     for(const row of data.slice(0,500))if(row&&typeof row==='object')for(const key of Object.keys(row)){
       keys.add(key);if(keys.size>=64)break
     }
     cols=keys.size?[...keys].slice(0,64):['Value']
     rows=data.map(row=>keys.size?cols.map(k=>Object.hasOwn(row??{},k)?text(row[k]):null):[text(row)])
   }else{
     rows=csv(code,type==='csv'?',':'\t',true)
     cols=(rows.shift()||[]).slice(0,64)
     if(!cols.length)throw Error('Empty table')
   }
   let order=-1,descending=false,offset=0
   const clipped=rows.length>=limit
   rows=rows.slice(0,limit)
   const bar=node('div','ws-row'),gridWrap=node('div','ws-tableArea'),tools=node('div','ws-row'),canvas=A.canvas(1200,410)
   const summary=node('span','ws-hint'),chart=button('Chart',()=>{canvas.hidden=!canvas.hidden;show()})
   const search=node('input');search.type='search';search.placeholder='Filter rows';search.setAttribute('aria-label','Filter rows')
   const numeric=cols.map((k,i)=>[i,k]).filter(([i])=>rows.slice(0,200).some(r=>r[i]!=null&&String(r[i]).trim()&&Number.isFinite(+r[i])))
   const column=select('Measure',numeric,()=>show())
   const style=select('Chart type',[['bar','Bars'],['line','Line']],()=>show())
   const prev=button('Previous rows',()=>{offset-=50;show()})
   const next=button('Next rows',()=>{offset+=50;show()})
   canvas.hidden=true;chart.hidden=!numeric.length;canvas.className='ws-chart'
   chart.id='toggleChart'
   bar.append(search,chart,column,style)
   tools.append(summary,node('span','ws-spacer'),prev,next)
   el.append(bar,canvas,gridWrap,tools)
   const collator=new Intl.Collator(undefined,{numeric:true,sensitivity:'base'})
   const num=v=>v!=null&&String(v).trim()&&Number.isFinite(+v)?+v:null
   function show(){
     const q=search.value.trim().toLowerCase()
     const current=rows.filter(row=>!q||row.some(v=>String(v).toLowerCase().includes(q)))
     if(order>=0)current.sort((a,b)=>{
       const x=num(a[order]),y=num(b[order])
       return (descending?-1:1)*(x!=null&&y!=null?x-y:collator.compare(a[order],b[order]))
     })
     const page=current.slice(offset,offset+50)
     gridWrap.replaceChildren(grid(cols,page,i=>{descending=order===i&&!descending;order=i;offset=0;show()},order,descending))
     prev.disabled=offset<=0;next.disabled=offset+50>=current.length
     summary.textContent=(page.length?offset+1:0)+'–'+(offset+page.length)+' of '+current.length.toLocaleString()+(clipped?' sampled':'')
     chart.setAttribute('aria-pressed',String(!canvas.hidden))
     column.hidden=style.hidden=canvas.hidden
     if(canvas.hidden)delete canvas.dataset.capture
     else{
       canvas.dataset.capture='chart'
       const idx=+column.value
       draw(canvas,cols[idx],page.map(r=>num(r[idx])),page.map(r=>text(r[0]).slice(0,14)),style.value)
     }
     A.updateTarget()
     doc.context=()=>[fieldName?clean(fieldName):'',summary.textContent,order>=0?'Sorted by '+clean(cols[order])+(descending?' descending':' ascending'):'',
       q?'Filter '+clean(q,80):'',canvas.hidden?'':'Chart of '+clean(cols[+column.value])].filter(Boolean).join(' · ')
     note('Select a heading to sort · Up to 10,000 rows and 64 columns.')
   }
   search.oninput=()=>{offset=0;show()}
   show()
 }
 function draw(c,name,values,labels,kind){
   const ctx=c.getContext('2d'),n=values.length
   const lo=Math.min(0,...values),hi=Math.max(0,...values)||(!lo?1:0)
   const y=v=>350-270*(v-lo)/(hi-lo),step=1030/Math.max(n,1),x=i=>128+(i+.5)*step
   ctx.fillStyle='#121e2b';ctx.fillRect(0,0,c.width,c.height)
   ctx.font='600 25px system-ui';ctx.fillStyle='#e5f1f9';ctx.fillText(String(name).slice(0,60),26,40)
   ctx.font='18px system-ui';ctx.textAlign='right'
   for(let i=0;i<=4;i++){
     const v=lo+(hi-lo)*i/4
     ctx.fillStyle='#9db1c7';ctx.fillText(String(+v.toPrecision(4)),112,y(v)+6)
     ctx.fillStyle='#324050';ctx.fillRect(128,y(v),1030,1)
   }
   ctx.strokeStyle='#60edc4';ctx.lineWidth=4;ctx.textAlign='center'
   ctx.beginPath()
   for(let i=0;i<n;i++){
     if(values[i]==null)continue
     ctx.fillStyle='#60d9bb'
     if(kind==='bar')ctx.fillRect(x(i)-step*.36,y(0),step*.72,y(values[i])-y(0))
     else{
       ctx.lineTo(x(i),y(values[i]))
       ctx.fillRect(x(i)-4,y(values[i])-4,8,8)
     }
     if(i%Math.max(1,Math.ceil(n/7))===0){
       ctx.fillStyle='#c4d3e2';ctx.fillText(labels[i],x(i),385,130)
     }
   }
   ctx.stroke()
 }
})()
