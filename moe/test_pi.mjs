import { strict as assert } from "node:assert";
import { test } from "node:test";
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import warp, {projectPath, syntaxFeedback, checkBundleReferences, buildBoundedCompactionPrompt, fallbackCompactionSummary, normalizeBrowserActions, findClosestSnippet, pruneExcessImages} from "./warp-pi.mjs";
import http from "node:http";
import { execFileSync } from "node:child_process";

test("syntax feedback parses local edits without executing the project", t => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "warp-syntax-"));
    t.after(() => fs.rmSync(cwd, {recursive:true,force:true}));
    process.env.WARP_PI_PYTHON = execFileSync("python",["-I","-S","-c","import sys; print(sys.executable)"],{encoding:"utf8"}).trim();
    const handlers = {};
    warp({on:(name,fn)=>handlers[name]=fn});
    const page=path.join(cwd,"index.html");
    fs.writeFileSync(page,"<script>new Lib.Good();new Lib.Missing()</script>");
    const warning=checkBundleReferences(page,{Lib:["Good"]});
    assert.match(warning,/Lib.Missing/);
    assert.doesNotMatch(warning,/Lib.Good/);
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

test("syntax feedback checks .js/.json and fallback grep works without rg", async t => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "warp-new-"));
    t.after(() => fs.rmSync(cwd, {recursive:true,force:true}));
    const goodJs = path.join(cwd, "ok.js");
    const badJs = path.join(cwd, "bad.js");
    const badEsmJs = path.join(cwd, "bad_esm.js");
    const badJson = path.join(cwd, "manifest.json");
    fs.writeFileSync(goodJs, "const alpha = 42;\nexport default alpha;\n");
    fs.writeFileSync(badJs, "function broken( {\n");
    fs.writeFileSync(badEsmJs, "import { x } from './a.js';\nexport function f() {\n  return (1 + 2));\n}\n");
    fs.writeFileSync(badJson, "{bad json");
    assert.equal(syntaxFeedback(goodJs), undefined);
    assert.match(syntaxFeedback(badJs), /Check syntax/);
    const esmErr = syntaxFeedback(badEsmJs);
    assert.match(esmErr, /line 3.*Unexpected token '\)'/);
    assert.doesNotMatch(esmErr, /Cannot use import statement outside a module/);
    assert.match(syntaxFeedback(badJson), /Invalid JSON/);

    const tools = {};
    const handlers = {};
    const prevPath = process.env.PATH;
    const prevAgentDir = process.env.PI_CODING_AGENT_DIR;
    t.after(() => {
        process.env.PATH = prevPath;
        if (prevAgentDir === undefined) delete process.env.PI_CODING_AGENT_DIR;
        else process.env.PI_CODING_AGENT_DIR = prevAgentDir;
        delete process.env.WARP_PI_BROWSER;
        delete process.env.WARP_PI_DYNAMIC;
        delete process.env.WARP_PI_WEBSEARCH;
    });
    process.env.PATH = "";
    process.env.PI_CODING_AGENT_DIR = cwd;
    process.env.WARP_PI_BROWSER = "1";
    process.env.WARP_PI_PLAN = "0";
    process.env.WARP_PI_DYNAMIC = "1";
    process.env.WARP_PI_WEBSEARCH = "1";
    warp({
        on: (name, fn) => handlers[name] = fn,
        registerTool: def => tools[def.name] = def,
    });
    assert.ok(tools.grep, "fallback grep registered when rg missing");
    assert.ok(tools.browser_check);
    assert.ok(tools.run_test);
    assert.ok(tools.web_search);
    assert.ok(tools.web_fetch);
    const res = await tools.grep.execute("1", {pattern:"alpha", glob:"*.js"}, null, null, {cwd});
    assert.match(res.content[0].text, /ok\.js:1: const alpha = 42;/);
});

test("delete_file, rename_file and run_command respect scope and flags", async t => {
    const folder = fs.mkdtempSync(path.join(os.tmpdir(), "warp-phase1-"));
    t.after(() => fs.rmSync(folder, {recursive:true,force:true}));
    const cwd = path.join(folder, "project");
    fs.mkdirSync(cwd);
    fs.writeFileSync(path.join(cwd, "old.js"), "export const v = 1;\n");
    fs.writeFileSync(path.join(cwd, "temp.txt"), "remove me\n");

    const prevAgent = process.env.PI_CODING_AGENT_DIR;
    t.after(() => {
        if (prevAgent === undefined) delete process.env.PI_CODING_AGENT_DIR;
        else process.env.PI_CODING_AGENT_DIR = prevAgent;
        delete process.env.WARP_PI_COMMANDS;
        delete process.env.WARP_PI_PLAN;
        delete process.env.WARP_PI_ALLOWED;
    });
    process.env.PI_CODING_AGENT_DIR = folder;
    process.env.WARP_PI_PLAN = "0";
    process.env.WARP_PI_COMMANDS = "1";
    process.env.WARP_PI_ALLOWED = "[]";

    const tools = {};
    const handlers = {};
    warp({
        on: (name, fn) => handlers[name] = fn,
        registerTool: def => tools[def.name] = def,
    });
    assert.ok(tools.delete_file);
    assert.ok(tools.rename_file);
    assert.ok(tools.run_command);

    handlers.before_agent_start();
    assert.equal(handlers.tool_call({toolName:"rename_file", input:{from:"old.js", to:"sub/new.js"}}, {cwd}), undefined);
    const renRes = await tools.rename_file.execute("1", {from:"old.js", to:"sub/new.js"}, null, null, {cwd});
    assert.match(renRes.content[0].text, /Renamed old\.js -> sub\/new\.js/);
    assert.equal(fs.existsSync(path.join(cwd, "old.js")), false);
    assert.equal(fs.readFileSync(path.join(cwd, "sub", "new.js"), "utf8"), "export const v = 1;\n");

    assert.equal(handlers.tool_call({toolName:"delete_file", input:{path:"temp.txt"}}, {cwd}), undefined);
    const delRes = await tools.delete_file.execute("2", {path:"temp.txt"}, null, null, {cwd});
    assert.match(delRes.content[0].text, /Deleted temp\.txt/);
    assert.equal(fs.existsSync(path.join(cwd, "temp.txt")), false);

    // Plan mode must not register delete_file/rename_file/run_command/goal_map/goal_note
    process.env.WARP_PI_PLAN = "1";
    process.env.WARP_PI_GOAL = "1";
    const planTools = {};
    warp({on: () => {}, registerTool: def => planTools[def.name] = def});
    assert.equal(planTools.delete_file, undefined);
    assert.equal(planTools.rename_file, undefined);
    assert.equal(planTools.run_command, undefined);
    assert.equal(planTools.goal_map, undefined);
    assert.equal(planTools.goal_note, undefined);
    assert.ok(planTools.read_document, "read_document available in Plan mode");

    // Build + Goal mode registers goal_map, goal_note, research_search, and read_document works locally
    process.env.WARP_PI_PLAN = "0";
    process.env.WARP_PI_BROWSER = "1";
    process.env.WARP_PI_WEBSEARCH = "1";
    process.env.WARP_PI_GOAL = "1";
    process.env.WARP_PI_PYTHON = execFileSync("python", ["-I", "-S", "-c", "import sys; print(sys.executable)"], {encoding: "utf8"}).trim();
    t.after(() => {
        delete process.env.WARP_PI_GOAL;
        delete process.env.WARP_PI_BROWSER;
        delete process.env.WARP_PI_WEBSEARCH;
    });
    const goalTools = {};
    warp({on: () => {}, registerTool: def => goalTools[def.name] = def});
    assert.ok(goalTools.goal_map);
    assert.ok(goalTools.goal_note);
    assert.ok(goalTools.research_search);
    assert.ok(goalTools.read_document);
    fs.writeFileSync(path.join(cwd, "data.csv"), "k,val\na,10\nb,20\n");
    const docRes = await goalTools.read_document.execute("3", {path: "data.csv"}, null, null, {cwd});
    assert.match(docRes.content[0].text, /mean=15/);
});

test("minified vendor bundle guard blocks wasteful read/grep without terminating", t => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "warp-minjs-"));
    t.after(() => fs.rmSync(cwd, {recursive: true, force: true}));
    fs.writeFileSync(path.join(cwd, "three.min.js"), "var THREE=(()=>{/*".padEnd(70 * 1024, "x") + "*/})();");
    fs.writeFileSync(path.join(cwd, "scene.js"), "const s = new THREE.Scene();\n");
    const prevApis = process.env.WARP_PI_BUNDLE_APIS;
    t.after(() => {
        if (prevApis === undefined) delete process.env.WARP_PI_BUNDLE_APIS;
        else process.env.WARP_PI_BUNDLE_APIS = prevApis;
    });
    process.env.WARP_PI_PLAN = "0";
    process.env.WARP_PI_STEPS = "10";
    process.env.WARP_PI_BUNDLE_APIS = JSON.stringify({THREE: ["Scene", "Mesh", "WebGLRenderer"]});
    const handlers = {};
    warp({on: (name, fn) => handlers[name] = fn});
    handlers.before_agent_start();
    const blocked = handlers.tool_call({toolName: "read", input: {path: "three.min.js"}}, {cwd});
    assert.equal(blocked.block, true);
    assert.equal(blocked.terminate, undefined);
    assert.match(blocked.reason, /WebGLRenderer/);
    const blockedGrep = handlers.tool_call({toolName: "grep", input: {path: "three.min.js", pattern: "Mesh"}}, {cwd});
    assert.equal(blockedGrep.block, true);
    assert.equal(blockedGrep.terminate, undefined);
    assert.equal(handlers.tool_call({toolName: "read", input: {path: "scene.js"}}, {cwd}), undefined);
});

test("WARP_PI_STABLE_TOOLS keeps tool schemas registered while strictly enforcing PLAN and toggle blocks", async t => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "warp-stable-"));
    t.after(() => fs.rmSync(cwd, {recursive: true, force: true}));
    fs.writeFileSync(path.join(cwd, "a.js"), "export const a = 1;\n");
    const keys = [
        "WARP_PI_STABLE_TOOLS", "WARP_PI_PLAN", "WARP_PI_BROWSER",
        "WARP_PI_DYNAMIC", "WARP_PI_COMMANDS", "WARP_PI_WEBSEARCH",
        "WARP_PI_VISION", "WARP_PI_NATIVE_VISION",
    ];
    const saved = Object.fromEntries(keys.map(k => [k, process.env[k]]));
    t.after(() => {
        for (const k of keys) {
            if (saved[k] === undefined) delete process.env[k];
            else process.env[k] = saved[k];
        }
    });
    process.env.WARP_PI_STABLE_TOOLS = "1";
    process.env.WARP_PI_PLAN = "1";
    process.env.WARP_PI_BROWSER = "1";
    process.env.WARP_PI_DYNAMIC = "0";
    process.env.WARP_PI_COMMANDS = "0";
    process.env.WARP_PI_WEBSEARCH = "0";
    process.env.WARP_PI_VISION = "0";
    process.env.WARP_PI_NATIVE_VISION = "0";

    const tools = {};
    const handlers = {};
    warp({on: (n, fn) => handlers[n] = fn, registerTool: def => tools[def.name] = def});
    for (const name of ["delete_file", "rename_file", "browser_check", "run_test", "run_command", "web_search", "web_fetch", "research_search"]) {
        assert.ok(tools[name], `expected stable schema registration for ${name}`);
    }
    handlers.before_agent_start();
    for (const [toolName, input] of [
        ["write", {path: "b.js", content: "x"}],
        ["edit", {path: "a.js"}],
        ["delete_file", {path: "a.js"}],
        ["run_command", {command: "echo hi"}],
        ["browser_check", {entry: "index.html"}],
        ["run_test", {kind: "node_test"}],
        ["web_search", {query: "test"}],
    ]) {
        const res = handlers.tool_call({toolName, input}, {cwd});
        assert.equal(res?.block, true, `${toolName} must be blocked in PLAN mode`);
        assert.equal(res?.terminate, undefined, `${toolName} block in stable mode should let model recover`);
    }
    await assert.rejects(() => tools.delete_file.execute("1", {path: "a.js"}, null, null, {cwd}), /PLAN mode/);
    await assert.rejects(() => tools.run_command.execute("2", {command: "echo hi"}, null, null, {cwd}), /PLAN mode/);
    await assert.rejects(() => tools.web_search.execute("3", {query: "x"}), /disabled/);
    assert.equal(handlers.tool_call({toolName: "read", input: {path: "a.js"}}, {cwd}), undefined);
});

test("session_before_compact bounds snowballed summaries, uses /reason/off, and falls back safely", async t => {
    const hugePrev = "## Goal\nBuild sakura game.\n" + "Old verbose log line.\n".repeat(2600) + "<modified-files>\nold.js\n</modified-files>";
    const prep = {
        firstKeptEntryId: "entry-keep-1",
        tokensBefore: 75401,
        previousSummary: hugePrev,
        messagesToSummarize: [
            {role: "user", content: [{type: "text", text: "Fix petal regrow"}, {type: "image", mimeType: "image/png", data: "A".repeat(100000)}]},
            {role: "assistant", content: [{type: "text", text: "Updated Game.js"}, {type: "toolCall", name: "edit", arguments: {path: "src/game/Game.js"}}]},
            {role: "toolResult", toolName: "edit", content: [{type: "text", text: "Successfully replaced 1 block(s)"}]},
        ],
        turnPrefixMessages: [],
        fileOps: {
            read: new Set(["src/main.js", "src/game/Game.js"]),
            written: new Set(["src/game/PetalVortex.js"]),
            edited: new Set(["src/game/Game.js"]),
        },
    };
    const prompt = buildBoundedCompactionPrompt(prep);
    assert.ok(prompt.user.length < 16000, `expected bounded compaction prompt, got ${prompt.user.length}`);
    assert.ok(!prompt.user.includes("AAAA".repeat(100)), "base64 image payload must not leak into summary prompt");
    assert.ok(!prompt.user.includes("<modified-files>"), "duplicate file-op tags should be stripped from previousSummary");

    const seen = [];
    let mode = "ok";
    const srv = http.createServer((req, res) => {
        let body = "";
        req.on("data", c => body += c);
        req.on("end", () => {
            seen.push({url: req.url, body: JSON.parse(body)});
            if (mode === "fail") {
                res.writeHead(500);
                res.end("boom");
                return;
            }
            res.writeHead(200, {"Content-Type": "application/json"});
            res.end(JSON.stringify({
                choices: [{
                    message: {
                        content: "## Goal\nSakura wind game.\n\n## Done / Open Issues / Next Steps\n- Fixed petal regrow in src/game/Game.js.\n- Next: move hero tree dynamically when harvested.",
                    },
                    finish_reason: "stop",
                }],
            }));
        });
    });
    await new Promise(ok => srv.listen(0, "127.0.0.1", ok));
    t.after(() => srv.close());
    const port = srv.address().port;

    const keys = ["WARP_PI_PORT", "WARP_PI_MODEL", "WARP_PI_RUN_ID"];
    const saved = Object.fromEntries(keys.map(k => [k, process.env[k]]));
    t.after(() => {
        for (const k of keys) {
            if (saved[k] === undefined) delete process.env[k];
            else process.env[k] = saved[k];
        }
    });
    process.env.WARP_PI_PORT = String(port);
    process.env.WARP_PI_MODEL = "qwen4";
    process.env.WARP_PI_RUN_ID = "a".repeat(32);

    const handlers = {};
    warp({on: (n, fn) => handlers[n] = fn});
    const out = await handlers.session_before_compact({preparation: prep, signal: new AbortController().signal});
    assert.equal(seen.length, 1);
    assert.equal(seen[0].url, `/reason/off/run/${"a".repeat(32)}/v1/chat/completions`);
    assert.equal(seen[0].body.max_tokens, 2600);
    assert.equal(out.compaction.firstKeptEntryId, "entry-keep-1");
    assert.equal(out.compaction.tokensBefore, 75401);
    assert.match(out.compaction.summary, /<read-files>\nsrc\/main\.js\n<\/read-files>/);
    assert.match(out.compaction.summary, /<modified-files>\nsrc\/game\/Game\.js\nsrc\/game\/PetalVortex\.js\n<\/modified-files>/);
    assert.ok(out.compaction.summary.length < 4000);

    // Server error falls back cleanly instead of throwing and looping forever
    mode = "fail";
    const fb = await handlers.session_before_compact({preparation: prep, signal: new AbortController().signal});
    assert.ok(fb?.compaction?.summary.includes("Recent Progress (Compacted Fallback)"));
    assert.ok(fb.compaction.summary.length < 12000);
    assert.deepEqual(fallbackCompactionSummary(prep).modifiedFiles, ["src/game/Game.js", "src/game/PetalVortex.js"]);

    // Aborted signal returns cancel cleanly
    const ac = new AbortController();
    ac.abort();
    const cancelled = await handlers.session_before_compact({preparation: prep, signal: ac.signal});
    assert.deepEqual(cancelled, {cancel: true});
});

test("Track 2: action normalization, outline tool, read_document limit alias, edit fuzzy snippet, deadline warning, and Windows shell hint", async t => {
    const cwd = fs.mkdtempSync(path.join(os.tmpdir(), "warp-t2-"));
    t.after(() => fs.rmSync(cwd, {recursive: true, force: true}));

    // 1. Action normalization
    const norm = normalizeBrowserActions([
        {type: "key", key: "ArrowRight"},
        {ms: 400},
        {key: "ArrowUp", ms: 700},
        {expression: "1 + 1"},
        {type: "hold", key: "w", ms: 500},
    ]);
    assert.deepEqual(norm.map(a => a.type), ["press", "wait", "hold", "eval", "hold"]);

    // 2. outline tool & read_document limit alias
    const pyFile = path.join(cwd, "sim.py");
    fs.writeFileSync(pyFile, "class Car:\n    def drive(self, dt):\n        return dt * 2\n\ndef reset():\n    pass\n");
    const jsFile = path.join(cwd, "world.js");
    fs.writeFileSync(jsFile, "export class World {\n  update(dt) {\n    return dt;\n  }\n}\nexport function spawnRoad(len) {\n  return len;\n}\n");
    const txtFile = path.join(cwd, "notes.txt");
    fs.writeFileSync(txtFile, Array.from({length: 40}, (_, i) => `line ${i + 1}`).join("\n"));

    const keys = ["WARP_PI_PYTHON", "WARP_PI_PLAN", "WARP_PI_COMMANDS", "WARP_PI_DEADLINE_MS", "WARP_PI_STEPS"];
    const saved = Object.fromEntries(keys.map(k => [k, process.env[k]]));
    t.after(() => {
        for (const k of keys) {
            if (saved[k] === undefined) delete process.env[k];
            else process.env[k] = saved[k];
        }
    });
    process.env.WARP_PI_PYTHON = execFileSync("python", ["-I", "-S", "-c", "import sys; print(sys.executable)"], {encoding: "utf8"}).trim();
    process.env.WARP_PI_PLAN = "0";
    process.env.WARP_PI_COMMANDS = "1";
    process.env.WARP_PI_STEPS = "20";
    process.env.WARP_PI_DEADLINE_MS = String(Date.now() + 90_000);

    const tools = {};
    const handlers = {};
    warp({on: (n, fn) => handlers[n] = fn, registerTool: def => tools[def.name] = def});
    assert.ok(tools.outline, "outline tool registered");

    const pyOut = await tools.outline.execute("1", {path: "sim.py"}, null, null, {cwd});
    assert.match(pyOut.content[0].text, /L1-3: class Car/);
    assert.match(pyOut.content[0].text, /def drive\(self, dt\)/);
    assert.match(pyOut.content[0].text, /L5-6: def reset\(\)/);

    const jsOut = await tools.outline.execute("2", {path: "world.js"}, null, null, {cwd});
    assert.match(jsOut.content[0].text, /L1-5: class World/);
    assert.match(jsOut.content[0].text, /update\(dt\)/);
    assert.match(jsOut.content[0].text, /L6-8: function spawnRoad\(len\)/);

    const docOut = await tools.read_document.execute("3", {path: "notes.txt", start_line: 1, limit: 12}, null, null, {cwd});
    assert.match(docOut.content[0].text, /line 12/);
    assert.doesNotMatch(docOut.content[0].text, /line 20/);

    // 3. Fuzzy edit mismatch snippet + one-time deadline warning
    handlers.before_agent_start();
    const editErr = handlers.tool_result({
        toolName: "edit",
        toolCallId: "e1",
        isError: true,
        input: {path: "world.js", oldText: "export function spawnRoad(length) {\n  return length;\n}"},
        content: [{type: "text", text: "Could not find exact text in world.js"}],
    }, {cwd});
    const merged = editErr.content.map(c => c.text).join("\n");
    assert.match(merged, /Closest lines in world\.js/);
    assert.match(merged, /L6: export function spawnRoad\(len\)/);
    assert.match(merged, /remaining on this turn's time limit/);
    assert.match(findClosestSnippet(jsFile, "spawnRoad(len)"), /L6:/);

    // Deadline warning fires only once per run
    const secondRes = handlers.tool_result({
        toolName: "read",
        toolCallId: "r2",
        isError: false,
        input: {path: "world.js"},
        content: [{type: "text", text: "ok"}],
    }, {cwd});
    assert.equal(secondRes, undefined);

    // 4. Windows cmd.exe hint on Unix shell failure
    const cmdRes = await tools.run_command.execute("4", {command: "wc -l world.js 2>/dev/null"}, null, null, {cwd});
    if (cmdRes.isError) {
        assert.match(cmdRes.content[0].text, /Windows cmd\.exe/);
    }
});

test("Track 4: smart image aging preserves KV cache below threshold and batch-prunes oldest images above threshold", () => {
    const mkMsg = (i) => ({
        role: "tool",
        content: [
            {type: "text", text: `shot ${i}`},
            {type: "image_url", image_url: {url: `data:image/png;base64,IMG${i}`}},
        ],
    });
    // Below threshold (6 <= 8): exact same array reference (0 KV cache mutation!)
    const six = Array.from({length: 6}, (_, i) => mkMsg(i));
    assert.strictEqual(pruneExcessImages(six, 8, 4), six);

    // Above threshold (10 > 8): keeps newest 4 images, replaces oldest 6 with text stubs
    const ten = Array.from({length: 10}, (_, i) => mkMsg(i));
    const aged = pruneExcessImages(ten, 8, 4);
    const remainingImgs = aged.flatMap(m => m.content).filter(b => b.type === "image_url");
    assert.equal(remainingImgs.length, 4);
    assert.deepEqual(
        remainingImgs.map(b => b.image_url.url),
        ["data:image/png;base64,IMG6", "data:image/png;base64,IMG7", "data:image/png;base64,IMG8", "data:image/png;base64,IMG9"],
    );
    assert.match(aged[0].content[1].text, /aged out to preserve context/i);
});
