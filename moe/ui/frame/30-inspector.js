// Changes live in this disposable frame. Keep bindings to the exact node
// rather than trusting a non-unique selector after a layout change.
;(()=>{
 const F=window.__warpFrame,edits=new Map(),stack=[]
 let selected
 const properties=['font-size','font-weight','line-height','letter-spacing','border-radius',
   'padding','margin','gap','opacity','color','background-color','border-color','translate']
 const mutable=(el,k,value)=>{
   if(!el?.isConnected||!properties.includes(k))throw Error('Select the element again.')
   if(!/^#[0-9a-f]{6}$/i.test(value)&&! /^-?\d{1,4}(\.\d+)?(px)?( -?\d{1,4}px)?$/.test(value))throw Error('Invalid style value.')
   if(!CSS.supports(k,value))throw Error('Unsupported property value.')
   if(!edits.has(el))edits.set(el,{original:el.getAttribute('style'),changes:{}})
   const record=edits.get(el)
   const last=stack.at(-1)
   if(!last||last.el!==el||last.k!==k||F.now()-last.time>650){
     stack.push({el,k,prior:el.getAttribute('style'),changes:{...record.changes},time:F.now()})
     if(stack.length>120)stack.shift()
   }else last.time=F.now()
   el.style.setProperty(k,value,'important');record.changes[k]=value
 }
 function restore(el,str){if(str===null)el.removeAttribute('style');else el.setAttribute('style',str)}
 function info(el,brief=false){
   if(!el?.isConnected)return null
   const rect=F.rect(el),selector=F.selector(el)
   if(brief)return {rect,selector}
   const style=getComputedStyle(el),values={}
   for(const key of properties)values[key]=style.getPropertyValue(key)
   values['font-family']=F.short(style.fontFamily)
   values.display=style.display
   const spacing=key=>['top','right','bottom','left'].map(k=>style.getPropertyValue(key+'-'+k))
   const styles=[]
   for(const sheet of [...document.styleSheets].slice(0,30)){
     try{
       for(const rule of [...sheet.cssRules].slice(0,500)){
         if(styles.length>=8)break
         if(rule.selectorText&&el.matches(rule.selectorText))styles.push(F.short(rule.selectorText,100)+' · '+(sheet.href?new URL(sheet.href).pathname.split('/').at(-1):'inline'))
       }
     }catch{}
   }
   return {rect,selector,values,styles,margin:spacing('margin'),padding:spacing('padding'),tag:el.localName,
     viewport:[innerWidth,innerHeight],scrollY}
 }
 const changes=()=>[...edits].filter(([el,r])=>el.isConnected&&Object.keys(r.changes).length)
   .map(([el,r])=>({selector:F.selector(el),changes:r.changes})).slice(0,30)
 const result=()=>({selected:info(selected),changes:changes(),undo:stack.length})
 F.on('inspect',({x,y,lock})=>{
   const el=document.elementFromPoint(x,y)
   if(!lock)return info(el,true)
   selected=el
   return result()
 })
 F.on('describe',()=>result())
 F.on('palette',()=>{
   const counts=new Map()
   for(const el of [...document.querySelectorAll('body, body *')].slice(0,850)){
     const r=el.getBoundingClientRect()
     if(!r.width||!r.height||r.bottom<0||r.top>innerHeight)continue
     const style=getComputedStyle(el)
     for(const c of [style.color,style.backgroundColor,style.borderTopWidth!=='0px'&&style.borderTopColor]){
       const parts=/^rgb\((\d+), (\d+), (\d+)\)/.exec(c)
       if(!parts)continue
       const hex='#'+parts.slice(1).map(s=>(+s).toString(16).padStart(2,'0')).join('')
       counts.set(hex,(counts.get(hex)||0)+1)
     }
   }
   return [...counts].sort((a,b)=>b[1]-a[1]).slice(0,12)
 })
 F.on('style',({key,value})=>{
   if(edits.size>=30&&!edits.has(selected))throw Error('Up to 30 elements per preview.')
   mutable(selected,key,value)
   return result()
 })
 F.on('undoStyle',()=>{
   const entry=stack.pop()
   if(entry){
     selected=entry.el;restore(selected,entry.prior);edits.get(selected).changes=entry.changes
   }
   return result()
 })
 F.on('resetStyle',()=>{
   for(const [el,r] of edits)restore(el,r.original)
   stack.length=0;edits.clear();return result()
 })
})()
