// GLSL fragment preview with common Shadertoy and GLSL sandbox uniforms.
;(()=>{
 const V=window.warpViewer
 V.shader=source=>{
   const canvas=document.createElement('canvas')
   V.scene.append(canvas)
   const gl=canvas.getContext('webgl2',{preserveDrawingBuffer:true})
   if(!gl)throw Error('WebGL 2 is unavailable. Check the browser graphics settings.')
   if(source.length>180000)throw Error('Choose a smaller fragment shader.')
   const program=gl.createProgram()
   function compile(kind,body){
     const shader=gl.createShader(kind)
     gl.shaderSource(shader,'#version 300 es\n'+body);gl.compileShader(shader)
     if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(shader))
     gl.attachShader(program,shader)
   }
   compile(gl.VERTEX_SHADER,'out vec2 vUv;\nvoid main(){vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);vUv=p;gl_Position=vec4(p*2.0-1.0,0.,1.);}')
   const uniforms={iTime:'float',iFrame:'int',iTimeDelta:'float',iResolution:'vec3',iMouse:'vec4',
     u_time:'float',u_resolution:'vec2',u_mouse:'vec2'}
   let text=source.replace(/^\s*#version[^\n]*/m,'').replace(/\bvarying\b/g,'in').replace(/\btexture2D\b/g,'texture')
   let preamble='precision highp float;\n'
   for(const [key,type] of Object.entries(uniforms)){
     if(!new RegExp('uniform\\s+[^;]*\\b'+key+'\\b').test(text))preamble+='uniform '+type+' '+key+';\n'
   }
   if(/\bgl_FragColor\b/.test(text)){text=text.replace(/\bgl_FragColor\b/g,'warpColor');preamble+='out vec4 warpColor;\n'}
   if(!/void\s+main\s*\(/.test(text)&&/void\s+mainImage\s*\(/.test(text)){
     preamble+='out vec4 sceneColor;\n';text+='\nvoid main(){mainImage(sceneColor,gl_FragCoord.xy);}'
   }
   compile(gl.FRAGMENT_SHADER,preamble+'#line 1\n'+text)
   gl.linkProgram(program)
   if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program))
   gl.useProgram(program)
   const u=Object.fromEntries(Object.keys(uniforms).map(k=>[k,gl.getUniformLocation(program,k)]))
   let count=0,last=0,elapsed=0,x=0,y=0,downX=0,downY=0
   function resize(){
     canvas.width=innerWidth;canvas.height=innerHeight
     gl.viewport(0,0,canvas.width,canvas.height)
     gl.uniform3f(u.iResolution,canvas.width,canvas.height,1);gl.uniform2f(u.u_resolution,canvas.width,canvas.height)
   }
   function point(e){x=e.clientX;y=canvas.height-e.clientY}
   canvas.onpointermove=point
   canvas.onpointerdown=e=>{point(e);downX=x;downY=y;canvas.setPointerCapture(e.pointerId)}
   canvas.onpointerup=canvas.onpointercancel=()=>{downX=-Math.abs(downX);downY=-Math.abs(downY)}
   resize();addEventListener('resize',resize)
   const draw=t=>{
     const dt=last?Math.max(0,Math.min(.25,(t-last)/1000)):0
     last=t;elapsed+=dt
     gl.uniform1f(u.iTime,elapsed);gl.uniform1f(u.u_time,elapsed)
     gl.uniform1i(u.iFrame,count++);gl.uniform1f(u.iTimeDelta,dt)
     gl.uniform4f(u.iMouse,x,y,downX,downY);gl.uniform2f(u.u_mouse,x,y)
     gl.drawArrays(gl.TRIANGLES,0,3);requestAnimationFrame(draw)
   }
   requestAnimationFrame(draw);V.badge.textContent=''
 }
})()
