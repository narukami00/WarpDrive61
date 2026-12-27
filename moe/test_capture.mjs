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
        WARP_PI_NATIVE_VISION:"1", WARP_PI_VISION:"0"
    });
    const tools={};
    warp({on:()=>{},registerTool:def=>tools[def.name]=def});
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
    } finally {process.stderr.write=write;}
    assert.equal(frames.length,4);
    assert.equal(new Set(frames.map(f=>f.file)).size,4);
    assert.ok(frames.some(f=>f.viewport[0]===390));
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
        WARP_PI_NATIVE_VISION:"1", WARP_PI_VISION:"0"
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
