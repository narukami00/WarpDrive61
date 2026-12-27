// Treat every notebook as untrusted data. Notebook HTML, JavaScript, widgets
// and embedded active content are ignored. Executions have a separate approval.
;(()=>{
 const A=window.warpStudio,{node,button,clean}=A
 const text=value=>Array.isArray(value)?value.join(''):String(value??'')
 function render(el,book,executed=false){
   if(!Array.isArray(book?.cells))throw Error('Expected a Jupyter notebook with a cells array.')
   const title=node('div','ws-row')
   const msg=node('small','ws-hint',book.cells.length+' cells · '+(executed?'Isolated execution results':'Saved outputs'))
   title.append(msg,node('span','ws-spacer'))
   if(!executed){
     const launch=button('Run notebook',()=>A.enter('run'),'play')
     launch.id='runNotebook';title.append(launch)
   }
   const scroll=node('div','ws-cells')
   el.replaceChildren(title,scroll)
   for(const [i,cell] of book.cells.slice(0,400).entries()){
     const box=node('article','ws-cell'),source=text(cell?.source).slice(0,120000)
     const code=cell?.cell_type==='code'
     box.append(node('small','ws-hint',code?'In ['+clean(String(cell.execution_count??' '),8)+'] · Cell '+(i+1):'Cell '+(i+1)))
     if(cell?.cell_type==='markdown'){
       const prose=node('div','markdown');prose.innerHTML=markdown(source);box.append(prose)
     }else box.append(node('pre','',source))
     const outputs=Array.isArray(cell?.outputs)?cell.outputs.slice(0,40):[]
     for(const out of outputs){
       const content=text(out?.data?.['text/plain']??out?.text??out?.evalue)
       const png=text(out?.data?.['image/png']).replace(/\s/g,'')
       if(png&&png.length<=2600000&&/^iVBORw0KGgo[A-Za-z0-9+/]*={0,2}$/.test(png)){
         const img=node('img');img.loading='lazy';img.alt='Output from cell '+(i+1);img.src='data:image/png;base64,'+png;box.append(img)
       }
       if(content)box.append(node('pre','ws-output',content.slice(0,48000)))
       else if(!png)box.append(node('small','ws-hint','Rich or interactive output omitted.'))
     }
     if(!executed){
       const ask=button('Ask about cell '+(i+1),()=>A.prompt('Review notebook cell '+(i+1)+'.'))
       box.append(ask)
     }
     scroll.append(box)
   }
   if(book.cells.length>400)scroll.append(node('small','ws-hint','Showing the first 400 cells.'))
 }
 A.showNotebook=render
 A.renderers.notebook=({el,code,note})=>{
   render(el,JSON.parse(code))
   note('Saved notebook · Python execution requires explicit approval in Run & terminal.')
 }
})()
