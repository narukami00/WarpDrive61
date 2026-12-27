// Rebuild with npm ci --ignore-scripts and node build.mjs. Viewer code is
// bundled locally and loaded on demand, with no browser dependency on a CDN.
import fs from "node:fs"
import path from "node:path"
import {fileURLToPath} from "node:url"
import {gzipSync} from "node:zlib"
import {createRequire} from "node:module"
const here=fileURLToPath(new URL(".",import.meta.url))
const dest=path.resolve(here,"../assets")
const dir=process.argv[2]?path.resolve(process.argv[2]):here
const {build}=createRequire(path.join(dir,"package.json"))("esbuild")
fs.mkdirSync(dest,{recursive:true})
const inputs={
 terminal:'import {Terminal} from "@xterm/xterm";import {FitAddon} from "@xterm/addon-fit";globalThis.StudioTerminal={Terminal,FitAddon}',
 graph:'import {instance} from "@viz-js/viz";globalThis.loadViz=instance',
 mermaid:'import mermaid from "mermaid";globalThis.mermaid=mermaid',
 three:[
   'export {Scene,Color,PerspectiveCamera,WebGLRenderer,AmbientLight,HemisphereLight,DirectionalLight,Box3,Vector3,Mesh,MeshStandardMaterial,GridHelper,SRGBColorSpace,DoubleSide,AnimationMixer,Clock,ACESFilmicToneMapping,LoadingManager} from "three"',
   ...["OBJLoader","GLTFLoader","STLLoader"].map(name=>'export {'+name+'} from "three/addons/loaders/'+name+'.js"'),
   'export {OrbitControls} from "three/addons/controls/OrbitControls.js"'
 ].join(";")
}
const licenses=new Map()
for(const [name,contents] of Object.entries(inputs)){
 const result=await build({stdin:{contents,resolveDir:dir},absWorkingDir:dir,metafile:true,target:"chrome120",
   bundle:true,minify:true,write:false,format:"iife",globalName:name==="three"?"StudioThree":undefined,legalComments:"inline"})
 const data=gzipSync(result.outputFiles[0].contents,{level:9})
 fs.writeFileSync(path.join(dest,name+".js.gz"),data)
 console.log(name,data.length)
 for(const input of Object.keys(result.metafile.inputs)){
   if(!input.includes("node_modules/"))continue
   const m=input.match(/^(.+?node_modules\/|node_modules\/)((?:@[^/]+\/)?[^/]+)/)
   if(!m)continue
   const folder=path.join(dir,m[1],m[2])
   if(!fs.existsSync(path.join(folder,"package.json")))continue
   const pkg=JSON.parse(fs.readFileSync(path.join(folder,"package.json")))
   const key=pkg.name+"@"+pkg.version
   if(licenses.has(key))continue
   const files=fs.readdirSync(folder).filter(f=>/^(LICENSE|LICENCE|COPYING|NOTICE)([.\-].*)?$/i.test(f))
   licenses.set(key,files.filter(f=>fs.statSync(path.join(folder,f)).isFile()).map(f=>fs.readFileSync(path.join(folder,f),"utf-8")).join("\n")||"License "+pkg.license)
 }
}
fs.copyFileSync(path.join(dir,"node_modules/@xterm/xterm/css/xterm.css"),path.join(dest,"terminal.css"))
fs.writeFileSync(path.join(dest,"NOTICES.txt"),[...licenses].sort().map(([key,l])=>key+"\n"+l.trim()).join("\n\n---\n\n"))

