// Fit a model to the camera using world-space bounds. No CDN, remote
// decoders or automatic downloads. Camera views match browser_check hooks.
;(()=>{
 const V=window.warpViewer
 V.model=async(ext,url,source)=>{
   await V.load('three')
   const T=window.StudioThree, scene=new T.Scene()
   scene.background=new T.Color(0x111926)
   const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true})
   renderer.setPixelRatio(Math.min(devicePixelRatio,2))
   renderer.toneMapping=T.ACESFilmicToneMapping
   renderer.toneMappingExposure=1.12
   V.scene.append(renderer.domElement)
   const camera=new T.PerspectiveCamera(40,1,.01,1000)
   const controls=new T.OrbitControls(camera,renderer.domElement)
   controls.enableDamping=true
   const manager=new T.LoadingManager()
   manager.setURLModifier(V.safe)
   manager.onError=uri=>V.fail(Error('Could not load local model resource '+String(uri).slice(0,120)))
   let model,animations=[]
   const material=()=>new T.MeshStandardMaterial({color:0x89ccd2,metalness:.1,roughness:.42,side:T.DoubleSide})
   if(ext==='obj'){
     model=new T.OBJLoader(manager).parse(source)
     model.traverse(n=>{if(n.isMesh)n.material=material()})
   }else if(ext==='stl'){
     const data=await (await fetch(url)).arrayBuffer()
     const geometry=new T.STLLoader(manager).parse(data)
     model=new T.Mesh(geometry,material())
   }else{
     const data=ext==='glb'?await (await fetch(url)).arrayBuffer():source
     const asset=await new T.GLTFLoader(manager).parseAsync(data,new URL('./',url).href)
     model=asset.scene;animations=asset.animations
   }
   scene.add(model)
   const box=new T.Box3().setFromObject(model)
   if(box.isEmpty())throw Error('The model has no visible geometry.')
   const center=box.getCenter(new T.Vector3()),s=box.getSize(new T.Vector3()).length()
   if(!Number.isFinite(s)||s<1e-10)throw Error('Invalid geometry bounds.')
   const light=new T.DirectionalLight(0xffead4,3.2)
   light.position.set(2,4,3);scene.add(light,new T.HemisphereLight(0xcde4ff,0xf4e6de,1.85))
   const rim=new T.DirectionalLight(0x7cd2ff,2)
   rim.position.set(-2,2,-4);scene.add(rim)
   const grid=new T.GridHelper(s*3,30,0x4a6778,0x283744)
   grid.position.set(center.x,box.min.y-s*.003,center.z)
   scene.add(grid)
   camera.near=s/1500;camera.far=s*150
   controls.minDistance=.04*s;controls.maxDistance=35*s
   const views={Perspective:[1,.63,1.5],Front:[0,0,1],Side:[1,0,0],Top:[0,1,.0001],Back:[0,0,-1]}
   const paint=()=>{controls.update();renderer.render(scene,camera)}
   function setView(name){
     const dist=s*1.64/Math.min(1,camera.aspect)
     camera.position.set(...views[name]).normalize().multiplyScalar(dist).add(center)
     controls.target.copy(center)
     camera.lookAt(center);paint()
   }
   const mixer=new T.AnimationMixer(model)
   for(const clip of animations.slice(0,1))mixer.clipAction(clip).play()
   let pose='Perspective'
   function resize(){
     camera.aspect=innerWidth/Math.max(1,innerHeight)
     camera.updateProjectionMatrix()
     renderer.setSize(innerWidth,innerHeight,false)
     setView(pose)
   }
   window.__inspect={
     views:()=>Object.keys(views),setView:name=>{pose=name;setView(name)},
     setDebug:on=>{model.traverse(n=>{
       if(n.isMesh)for(const m of [n.material].flat())m.wireframe=on
     });paint()},
   }
   addEventListener('resize',resize);resize()
   let last=performance.now()
   function draw(t){
     mixer.update(Math.min(.12,Math.max(0,(t-last)/1000)));last=t
     paint();requestAnimationFrame(draw)
   }
   requestAnimationFrame(draw)
   V.badge.textContent=renderer.info.render.triangles.toLocaleString()+' triangles  ·  Drag to orbit  /  Scroll to zoom'+(animations.length?'  /  Animated':'')
 }
})()
