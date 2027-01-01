import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";

import path from "node:path";
import {execFileSync} from "node:child_process";
import warp from "./warp-pi.mjs";

test("Pi streams captures from Chrome and returns tool details", async t=>{
    const tmp=fs.realpathSync(fs.mkdtempSync(path.join(process.cwd(),"warp-inspect-")));
    t.after(()=>fs.rmSync(tmp,{recursive:true,force:true}));
    const cwd=path.join(tmp,"draft");
    fs.mkdirSync(cwd);
    fs.writeFileSync(path.join(cwd,"index.html"),"<body><p>ready</p></body>");
    Object.assign(process.env,{
        WARP_PI_PYTHON:execFileSync("python",["-c","import sys; print(sys.executable)"],{encoding:"utf8"}).trim(),
        WARP_PI_BROWSER:"1", WARP_PI_WEB:"index.html", WARP_PI_PLAN:"0", WARP_PI_SHOTS:path.join(tmp,"shots"),
        WARP_PI_NATIVE_VISION:"1", WARP_PI_VISION:"0", WARP_PI_RASTER:"1"
    });
    const tools={},handlers={};
    warp({on:(name,fn)=>handlers[name]=fn,registerTool:def=>tools[def.name]=def});
    const frames=[];
    const write=process.stderr.write;
    process.stderr.write=function(line,...args){
        if(String(line).startsWith("[WarpShot] ")) {
            frames.push(JSON.parse(line.slice(11)));
            return true;
        }
        return write.call(this,line,...args);
    };
    try {
        for(const mode of ["quick","standard","deep"]){
            const result=await tools.browser_check.execute("run",{mode,entry:"index.html"},undefined,null,{cwd});
            assert.equal(result.isError,false,result.content[0].text);
            assert.equal(result.details.mode,mode);
            assert.equal(result.content.filter(x=>x.type==="image").length,mode==="quick"?0:mode==="standard"?2:1);
        }
        fs.writeFileSync(path.join(cwd, "study.svg"), '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><path fill="red" d="M0 0 H100 V100 H0Z"/></svg>');
        const study = await tools.browser_check.execute("study", {mode:"quick", entry:"study.svg", art_proof:true},undefined,null,{cwd});
        assert.equal(study.isError,false,study.content[0].text);
        const imgs = study.content.filter(x=>x.type==="image");
        assert.equal(imgs.length,2,JSON.stringify(study.details).slice(-550));
        assert.equal(Buffer.from(imgs[1].data,"base64").readUInt32BE(16),672);
        assert.ok(!fs.existsSync(path.join(cwd,study.details.artProof)));
        fs.writeFileSync(path.join(cwd,"marks.paint.txt"),"canvas 100 100 #ffffff\nbrush #101010 8 8 20 70 80");
        const painting = await tools.paintover.execute("paint", {action:"paint", job:"marks.paint.txt"},undefined,null,{cwd});
        assert.equal(painting.isError,false,painting.content[0].text);
        assert.equal(painting.content.filter(x=>x.type==="image").length,2);
        assert.ok(fs.existsSync(path.join(cwd,"marks.png")));
        process.env.WARP_PI_ART_REVIEW="1";
        try {
            const note=await handlers.tool_result({toolName:"paintover",input:{action:"paint"},content:painting.content},{cwd});
            assert.match(note.content.at(-1).text,/polish pass/);
        } finally { delete process.env.WARP_PI_ART_REVIEW; }
    } finally {process.stderr.write=write;}
    assert.equal(frames.length,7);
    assert.equal(new Set(frames.map(f=>f.file)).size,7);
    assert.ok(frames.some(f=>f.viewport?.[0]===390));
});

test("browser_check auto-upgrades quick+screenshot to deep and loads warp-tests.json macros", async t=>{
    const tmp=fs.realpathSync(fs.mkdtempSync(path.join(process.cwd(),"warp-macro-")));
    t.after(()=>fs.rmSync(tmp,{recursive:true,force:true}));
    const cwd=path.join(tmp,"draft");
    fs.mkdirSync(cwd);
    fs.writeFileSync(path.join(cwd,"index.html"),"<body><button id='go' onclick='document.body.style.background=\"#22c55e\";this.innerText=\"ran\"'>start</button></body>");
    fs.writeFileSync(path.join(cwd,"warp-tests.json"),JSON.stringify({
        macros:{
            click_and_snap:{
                entry:"index.html",
                actions:[
                    {type:"click",selector:"#go"},
                    {type:"screenshot",label:"after-click"}
                ]
            }
        }
    }));
    Object.assign(process.env,{
        WARP_PI_PYTHON:execFileSync("python",["-c","import sys; print(sys.executable)"],{encoding:"utf8"}).trim(),
        WARP_PI_BROWSER:"1", WARP_PI_WEB:"index.html", WARP_PI_PLAN:"0", WARP_PI_SHOTS:path.join(tmp,"shots"),
        WARP_PI_NATIVE_VISION:"1", WARP_PI_VISION:"0", WARP_PI_RASTER:"1"
    });
    const tools={};
    warp({on:()=>{},registerTool:def=>tools[def.name]=def});
    // Passing mode="quick" with a screenshot macro must auto-upgrade to deep without throwing
    const result=await tools.browser_check.execute("run",{mode:"quick",macro:"click_and_snap"},undefined,null,{cwd});
    assert.equal(result.isError,false,result.content[0].text);
    assert.equal(result.details.mode,"deep");
    assert.match(result.content[0].text,/ran/);
    assert.ok(result.content.some(c=>c.type==="image"),"upgraded deep check attaches image under native vision");
});


test("Guided art transfers a successful named render only, never an unrelated view", async t=>{
    const saved={...process.env};
    t.after(()=>{process.env=saved;});
    Object.assign(process.env,{WARP_PI_BROWSER:"1",WARP_PI_PLAN:"0",WARP_PI_ART_REVIEW:"1",
        WARP_PI_ART_TARGET:"output.svg",WARP_PI_DEADLINE_MS:String(Date.now()+300000)});
    const handlers={}, turns=[];
    warp({on:(name,fn)=>{if(name==="turn_end") turns.push(fn);else handlers[name]=fn;}});
    let stopped=0;
    const ctx={abort:()=>stopped++};
    async function exercise(name,isError=false){
        await handlers.tool_result({toolName:"browser_check",input:{entry:name},content:[{type:"image"}],isError},ctx);
        turns[0]({toolResults:[{isError}]},ctx);
    }
    await exercise("other.svg");
    await exercise("output.svg",true);
    assert.equal(stopped,0);
    await exercise("output.svg");
    assert.equal(stopped,1);
});

test("Pi expands explicit pose slots only on SVG draft edits", async t=>{
    const saved={...process.env};
    const cwd=fs.realpathSync(fs.mkdtempSync(path.join(process.cwd(),"warp-pose-")));
    t.after(()=>{process.env=saved;fs.rmSync(cwd,{recursive:true,force:true});});
    Object.assign(process.env,{WARP_PI_BROWSER:"1",WARP_PI_PLAN:"0",WARP_PI_FIGURES:"1",WARP_PI_ALLOWED:"[]",
        WARP_PI_PYTHON:execFileSync("python",["-c","import sys;print(sys.executable)"],{encoding:"utf8"}).trim()});
    const handlers={};
    warp({on:(name,fn)=>handlers[name]=fn,registerTool:()=>{}});
    const f=path.join(cwd,"runner.svg");
    const svg='<svg xmlns="http://www.w3.org/2000/svg"><!--pose person right 139 90 126 187 232 69 205 133 199 335 75 325 #ce815c #3d2823 #21908d #34425d--></svg>';
    fs.writeFileSync(f,svg);
    const patch=await handlers.tool_result({toolName:"write",input:{path:f},content:[]},{cwd});
    assert.match(patch.content[0].text,/articulated figures/);
    const result=fs.readFileSync(f,"utf8");
    assert.match(result,/data-part="near-arm"/);
    await handlers.tool_result({toolName:"edit",input:{path:f},content:[]},{cwd});
    assert.equal(fs.readFileSync(f,"utf8"),result);
});
