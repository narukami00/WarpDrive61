// Local evidence only. Do not inspect form values, copy document text, or
// promise contrast data on blended, photographic or translucent backgrounds.
;(()=>{
 const F=window.__warpFrame
 const rgb=c=>{
   const m=/^rgb\((\d+), (\d+), (\d+)\)$/.exec(c)
   return m?m.slice(1).map(x=>Number(x)/255):null
 }
 const lum=c=>c.reduce((n,v,i)=>n+[.2126,.7152,.0722][i]*(v<=.04045?v/12.92:Math.pow((v+.055)/1.055,2.4)),0)
 function background(e){
   let found=null
   for(let el=e;el;el=el.parentElement){
     const s=getComputedStyle(el)
     if(+s.opacity<1||s.mixBlendMode!=='normal'||s.filter!=='none'||s.backdropFilter!=='none')return
     if(!found){
       if(s.backgroundImage!=='none')return
       if(s.backgroundColor==='rgba(0, 0, 0, 0)')continue
       found=rgb(s.backgroundColor);if(!found)return
     }
   }
   return found
 }
 F.on('audit',()=>{
   const issues=[],controls=[],w=innerWidth,h=innerHeight,counts=new Map()
   function add(key,title,el,r,detail){
     const prior=counts.get(key)||0
     if(prior>=3||issues.length>=18)return
     const left=Math.max(0,r.left),top=Math.max(0,r.top)
     const rw=Math.min(w,r.right)-left,rh=Math.min(h,r.bottom)-top
     if(rw<=0||rh<=0)return
     counts.set(key,prior+1)
     issues.push({title,selector:F.selector(el),detail,
       box:[left/w,top/h,rw/w,rh/h].map(v=>Math.round(v*1000))})
   }
   const elements=[...document.querySelectorAll('body *')].slice(0,1400)
   for(const el of elements){
     if(F.sensitive(el)||!(el instanceof HTMLElement))continue
     const r=el.getBoundingClientRect()
     if(r.width<1||r.height<1||r.right<0||r.bottom<0||r.left>=w||r.top>=h)continue
     const s=getComputedStyle(el)
     if(s.visibility!=='visible'||+s.opacity<.1||s.display==='none')continue
     if(el.matches('button,a[href],input:not([type=hidden]),textarea,select,[role=button],[role=tab]')&&
        !el.disabled&&s.pointerEvents!=='none'){
       if(r.width<24||r.height<24)
         add('small','Small target',el,r,Math.round(r.width)+' × '+Math.round(r.height)+' px. Check hit area and spacing on touch screens.')
       if((r.left< -2||r.right>w+2)&&document.documentElement.scrollWidth>w+2)
         add('edge','Offscreen control',el,r,'The control extends beyond this viewport. Check wrapping and responsive widths.')
       if(!el.innerText?.trim()&&!el.labels?.length&&!el.getAttribute('aria-label')&&!el.getAttribute('aria-labelledby')&&
          !el.getAttribute('title')&&!el.querySelector('img[alt],svg title')&&!el.matches('input[type=submit],input[type=button]'))
         add('name','Check accessible name',el,r,'This control has no apparent label. Check its accessible name.')
       if(controls.length<80)controls.push([el,r])
     }
     if(![...el.childNodes].some(n=>n.nodeType===3&&n.textContent.trim()))continue
     if(s.textOverflow!=='ellipsis'&&((['hidden','clip'].includes(s.overflowX)&&el.scrollWidth>el.clientWidth+3)||
         (['hidden','clip'].includes(s.overflowY)&&el.scrollHeight>el.clientHeight+3))){
       add('clip','Text may be clipped',el,r,'Text exceeds its container. Check the offset and wrapping at this width.')
     }
     const fg=rgb(s.color),bg=fg&&background(el)
     if(!bg)continue
     const a=lum(fg),b=lum(bg),ratio=(Math.max(a,b)+.05)/(Math.min(a,b)+.05)
     const size=parseFloat(s.fontSize),large=size>=24||size>=18.66&&parseFloat(s.fontWeight)>=700
     if(ratio<(large?3:4.5))add('contrast','Low text contrast',el,r,'Estimated '+ratio.toFixed(2)+':1 on the declared background. Check readability.')
   }
   for(let i=0;i<controls.length;i++)for(let j=0;j<i;j++){
     const [el,r]=controls[i],[other,o]=controls[j]
     if(el.contains(other)||other.contains(el))continue
     const x=Math.max(0,Math.min(r.right,o.right)-Math.max(r.left,o.left))
     const y=Math.max(0,Math.min(r.bottom,o.bottom)-Math.max(r.top,o.top))
     if(x*y>.3*Math.min(o.width*o.height,r.width*r.height)){
       add('overlap','Overlapping controls',el,r,'Shares a hit area with '+F.selector(other)+'. Check input and stacking.')
     }
   }
   return {issues,viewport:[w,h],scroll:[scrollX,scrollY],count:elements.length}
 })
})()
