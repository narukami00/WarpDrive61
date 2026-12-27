// Runs inside the untrusted, opaque draft frame. No credentials or Work APIs.
;(()=>{
  const send = (kind,detail='') => parent.postMessage({warpPreview:kind,detail},'*')
  const short = s => String(s).replace(/[\r\n\t]+/g,' ').slice(0,240)
  const local = s => short(s).replace(/^https?:\/\/[^/]+\/preview\/[a-f0-9]{32}\//,'').split(/[?#]/)[0]
  const seen = new Set()
  function issue(text){
    text=short(text)
    if(seen.size>=12 || seen.has(text))return
    seen.add(text)
    send('issue',text)
  }
  addEventListener('securitypolicyviolation', e=>{
    issue('Blocked by sandbox · '+local(e.blockedURI)+' ('+e.effectiveDirective+')')
  })
  addEventListener('error', e=>{
    const url=e.target?.src||e.target?.href
    if(url)issue('Could not load · '+local(url))
    else if(e.message)issue((e.filename?local(e.filename)+':'+e.lineno+' · ':'')+e.message)
  },true)
  addEventListener('unhandledrejection',e=>issue('Unhandled promise · '+(e.reason?.message||e.reason)))
  const log=console.error.bind(console)
  console.error=(...args)=>{
    log(...args)
    issue('Console · '+args.slice(0,3).map(a=>typeof a==='string'?short(a):short(a?.message??'[object]')).join(' '))
  }
  addEventListener('message',e=>{
    if(e.source!==parent || e.data?.warpPreview!=='pick')return
    const {x,y,request}=e.data
    let el=document.elementFromPoint(x,y)
    const parts=[]
    for(;el && parts.length<4;el=el.parentElement){
      if(el.id){parts.unshift('#'+CSS.escape(el.id));break}
      let part=el.localName
      if(el.classList.length)part+='.'+CSS.escape(el.classList[0])
      if(el.parentElement && el.parentElement.querySelectorAll(':scope > '+part).length>1)
        part+=':nth-child('+(Array.prototype.indexOf.call(el.parentElement.children,el)+1)+')'
      parts.unshift(part)
    }
    parent.postMessage({warpPreview:'picked',request,detail:short(parts.join(' > ')),scrollX,scrollY},'*')
  })
  send('ready')
})()
