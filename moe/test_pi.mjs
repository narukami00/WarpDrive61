import { strict as assert } from "node:assert";
import { test } from "node:test";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import warp, {projectPath, syntaxFeedback} from "./warp-pi.mjs";
import { execFileSync } from "node:child_process";

test("syntax feedback parses local edits without executing the project", t => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "warp-syntax-"));
    t.after(() => fs.rmSync(cwd, {recursive:true,force:true}));
    process.env.WARP_PI_PYTHON = execFileSync("python",["-I","-S","-c","import sys; print(sys.executable)"],{encoding:"utf8"}).trim();
    const handlers = {};
    warp({on:(name,fn)=>handlers[name]=fn});
    for (const [name,valid,bad] of [
        ["test.py","raise Exception('never run')","a = 42\nelif x:"],
        ["test.mjs","export const x = 5; throw Error()","const x = 2;\nlet = ;"],
        ["test.cjs","throw Error()","let x = 2;\nconst a = ;"],
    ]) {
        const file=path.join(cwd,name);
        fs.writeFileSync(file,valid);
        assert.equal(syntaxFeedback(file),undefined);
        fs.writeFileSync(file,bad);
        const patch=handlers.tool_result({toolName:"edit",input:{path:file},content:[]},{cwd});
        assert.match(patch.content[0].text,/line 2.*SyntaxError/);
    }
});

test("file scope, budget, backups and result clipping", t => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "warp-test-"));
    t.after(() => fs.rmSync(folder, {recursive:true,force:true}));
    const cwd = path.join(folder, "project");
    fs.mkdirSync(cwd);
    const file = path.join(cwd, "input.py");
    fs.writeFileSync(file, "original");
    for (const target of ["../sibling", ".git/config", ".env", ".env.local", "a/.ssh/key", "~/.bashrc", "@outside", "data:extra", "nul.txt", "sub/COM1"]) {
        assert.throws(() => projectPath(cwd,target,true));
    }
    const linked = path.join(cwd, "junction");
    fs.symlinkSync(folder,linked,process.platform==="win32"?"junction":"dir");
    assert.throws(() => projectPath(cwd,"junction/secret",false));
    fs.unlinkSync(linked);
    const handlers = {};
    const api = {on:(name,fn)=>handlers[name]=fn};
    process.env.PI_CODING_AGENT_DIR=folder;
    process.env.WARP_PI_STEPS="4";
    process.env.WARP_PI_PLAN="0";
    process.env.WARP_PI_ALLOWED="[]";
    warp(api);
    const call=(toolName,filename,content="example")=>handlers.tool_call({toolName,input:{path:filename,content}}, {cwd});
    handlers.before_agent_start();
    assert.equal(call("edit","input.py"),undefined);
    fs.writeFileSync(file,"later");
    assert.equal(call("write","input.py"),undefined);
    const entries=fs.readdirSync(path.join(folder,"backups"));
    assert.equal(entries.length,1);
    assert.equal(fs.readFileSync(path.join(folder,"backups",entries[0],"files","input.py"),"utf8"),"original");
    assert.equal(call("read","input.py"),undefined);
    assert.equal(call("find","."),undefined);
    assert.equal(call("read","input.py").terminate,true);
    handlers.before_agent_start();
    assert.equal(call("write","input.py","   ").block,true);
    assert.equal(fs.readFileSync(file,"utf8"),"later");
    handlers.before_agent_start();
    call("read","input.py");call("read","input.py");
    assert.equal(call("read","input.py").block,true);
    const patch=handlers.tool_result({toolName:"read",content:[{type:"text",text:"x".repeat(20000)}]});
    assert.ok(patch.content[0].text.length<9200);
    process.env.WARP_PI_PLAN="1";
    warp(api);
    handlers.before_agent_start();
    assert.equal(call("write","input.py").block,true);
    assert.equal(call("bash",".").block,true);
    assert.equal(call("read","input.py"),undefined);
    process.env.WARP_PI_PLAN="0";
    process.env.WARP_PI_ALLOWED='["ledger.py","report.py"]';
    warp(api);
    handlers.before_agent_start();
    assert.equal(call("write","_t.py").block,true);
    assert.equal(call("edit","input.py").block,true);
    assert.equal(call("write","./ledger.py"),undefined);
    assert.equal(call("read","SPEC.md"),undefined);
});

test("an unmatched tool closing tag gets one retry without executing the text", () => {
    const handlers = {};
    warp({on:(name, fn) => handlers[name] = fn});
    const event = {
        outcome:"completed", toolResults:[], messageEntryId:"reply", entries:[],
        message:{role:"assistant", stopReason:"stop",
            content:[{type:"text", text:"<function=ls></function></tool_call>"}]},
    };
    handlers.before_agent_start();
    const retry = handlers.turn_end(event);
    assert.equal(retry.continue, true);
    assert.equal(retry.entries[0].targetId, "reply");
    assert.equal(retry.entries[0].replacement, null);
    assert.equal(retry.entries[1].type, "custom_message");
    assert.equal(handlers.turn_end(event), undefined);
    handlers.before_agent_start();
    assert.equal(handlers.turn_end({...event, toolResults:[{}]}), undefined);
    event.message.content[0].text = "Ordinary final response.";
    assert.equal(handlers.turn_end(event), undefined);
});
