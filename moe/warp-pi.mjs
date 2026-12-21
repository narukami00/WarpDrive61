// Loaded explicitly by the WarpDrive61 launcher. No npm dependencies.
import {fileURLToPath} from "node:url";
import fs from "node:fs";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";

const readOnly = new Set(["read", "grep", "find", "ls"]);
const changes = new Set(["write", "edit"]);
const stop = reason => ({ block: true, reason, terminate: true });

// Only parse the edited file. Never import the project or run generated code.
export function syntaxFeedback(file) {
    const ext = path.extname(file).toLowerCase();
    const python = ext === ".py" || ext === ".pyi";
    if (!python && ext !== ".mjs" && ext !== ".cjs") return;
    const exe = python ? process.env.WARP_PI_PYTHON : process.execPath;
    if (!exe || !path.isAbsolute(exe) || fs.statSync(file).size > 512 * 1024) return;
    const args = python ? ["-I", "-S", "-c",
        "import sys; compile(sys.stdin.buffer.read().decode('utf-8-sig'), '<edited>', 'exec')"]
        : ["--check", "--input-type=" + (ext === ".mjs" ? "module" : "commonjs")];
    const check = spawnSync(exe, args, {
        input: fs.readFileSync(file), encoding: "utf8", timeout: 3000,
        windowsHide: true, maxBuffer: 65536,
    });
    if (check.error || check.status === null) return "Syntax check unavailable.";
    if (check.status) {
        const line = check.stderr.match(/(?:<edited>", line |\[stdin\]:)(\d+)/)?.[1];
        const message = check.stderr.match(/^(?:Syntax|Indentation|Tab|UnicodeDecode)Error: .+$/m)?.[0];
        return "File saved. Check syntax" + (line ? " at line " + line : "") +
            ". " + (message || "Parser rejected the file.").slice(0, 200) + " Fix before finishing.";
    }
}

// This limits the built-in file tools. It is not a filesystem sandbox.
export function projectPath(cwd, input, writing) {
    const root = fs.realpathSync(cwd);
    if (typeof input !== "string" || input.startsWith("~") || input.startsWith("@"))
        throw Error("Use an ordinary path relative to the project.");
    const file = path.resolve(root, input);
    const rel = path.relative(root, file);
    if (rel === ".." || rel.startsWith(".." + path.sep) || path.isAbsolute(rel))
        throw Error("Outside project.");
    let current = root;
    for (const part of rel.split(path.sep).filter(Boolean)) {
        if (/[:]|[. ]$/.test(part) || /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(part)
            || /^(\.git|\.env(?:\..*)?|\.ssh|\.pi|\.codex|\.npmrc|\.aws)$/i.test(part))
            throw Error("Protected project path.");
        current = path.join(current, part);
        const stat = fs.lstatSync(current, {throwIfNoEntry: false});
        if (stat?.isSymbolicLink() || (writing && stat?.isFile() && stat.nlink > 1))
            throw Error("Linked path. Choose a regular project file.");
    }
    if (writing && !rel) throw Error("Expected a file path.");
    return {file, rel, root};
}

export default function warp(pi) {
    const max = Number(process.env.WARP_PI_STEPS || 32);
    const plan = process.env.WARP_PI_PLAN === "1";
    const browser = process.env.WARP_PI_BROWSER === "1";
    const web = browser && !plan && process.env.WARP_PI_WEB;
    if (web) pi.registerTool({
        name:"browser_check", label:"Chrome check",
        description:"Smoke-test the approved HTML draft in temporary Chrome. Reports startup errors and canvas key errors.",
        parameters:{type:"object",properties:{},additionalProperties:false},
        async execute(_id,_params,_signal,_update,ctx) {
            const check = spawnSync(process.env.WARP_PI_PYTHON,
                ["-P",fileURLToPath(new URL("./webcheck.py",import.meta.url)),"--check"],
                {cwd:ctx.cwd,timeout:32000,windowsHide:true,encoding:"utf8"});
            if (check.status !== 0) throw Error("Chrome check unavailable");
            const report = JSON.parse(check.stdout);
            const text = report.error || report.errors.join("\n") || "Passed: "+report.checks.join(", ");
            return {content:[{type:"text",text:"[Warp] Chrome · "+text}],details:report};
        },
    });
    const allowed = JSON.parse(process.env.WARP_PI_ALLOWED || "[]");
    let count = 0, repeated = 0, last, archive, corrected;
    const saved = new Set();
    pi.on("before_agent_start", () => {
        count = repeated = 0;
        last = archive = undefined;
        corrected = false;
        saved.clear();
    });
    pi.on("turn_end", (event, ctx) => {
        const usage = event.message?.usage;
        if (!usage) return;
        const cached = usage.cacheRead || 0;
        const prompt = (usage.input || 0) + cached + (usage.cacheWrite || 0);
        const summary = `${count}/${max} calls · ${prompt} input · ${cached} cached · ${usage.output} out`;
        if (ctx.hasUI) ctx.ui.setStatus("warp", summary);
        else process.stderr.write("[Warp] " + summary + "\n");
    });
    // A malformed call may arrive as plain assistant text with a normal stop.
    // Never execute that text. Allow one fresh model decision through Pi.
    pi.on("turn_end", event => {
        if (corrected || event.outcome !== "completed" || event.toolResults.length ||
            event.message.role !== "assistant" || event.message.stopReason !== "stop") return;
        const text = event.message.content.filter(c => c.type === "text").map(c => c.text).join("");
        if (!/<function=(read|ls|grep|find|write|edit|browser_check)>[\s\S]*<\/function>\s*<\/tool_call>\s*$/.test(text)) return;
        corrected = true;
        process.stderr.write("[Warp] No tool ran. Requesting one corrected response.\n");
        return {
            entries: [...event.entries,
                {type:"context_edit", targetId:event.messageEntryId, replacement:null},
                {type:"custom_message",customType:"warp-retry",display:false,
                 content:"Your previous text was not a valid tool call. No action occurred. Continue the task. To use a tool, begin with <tool_call> then <function=NAME> and the parameter blocks. Close both tags. No introductory text."}],
            continue:true,
        };
    });
    pi.on("session_compact", (_, ctx) => {
        if (!ctx.hasUI) process.stderr.write("[Warp] Earlier turns compacted.\n");
    });
    pi.on("tool_call", (event, ctx) => {
        const {toolName: name, input} = event;
        const writing = changes.has(name);
        if (!(web && name === "browser_check") && !readOnly.has(name) && !(writing && !plan)) return stop("Tool disabled for this profile.");
        const signature = name + JSON.stringify(input);
        repeated = signature === last ? repeated + 1 : 1;
        last = signature;
        if (++count > max || repeated >= 3) {
            const reason = count > max ? "Tool budget reached." : "Repeated identical tool call.";
            process.stderr.write("[Warp] " + reason + "\n");
            return stop(reason);
        }
        try {
            const {file, rel, root} = projectPath(ctx.cwd, input.path ?? ".", writing);
            if (browser) {
                if (rel.split(path.sep).some(part => part.startsWith(".") ||
                    /^(?:node_modules|target|__pycache__|build|dist|venv|vendor)$/i.test(part)))
                    return stop("Hidden and build directories are excluded.");
                if ((name === "grep" || name === "find") &&
                    [input.glob, name === "find" && input.pattern].some(v =>
                        typeof v === "string" && (path.isAbsolute(v) || v.includes(":") || v.split(/[\\/]/).includes(".."))))
                    return stop("Use a search pattern inside this project.");
                if (name === "write" && Buffer.byteLength(input.content ?? "", "utf8") > 512*1024)
                    return stop("Preview files cannot exceed 512 KiB.");
            }
            if (writing && allowed.length && !allowed.includes(rel))
                return stop("File outside the --allow-edit list. No change made.");
            // Pi sometimes tries to "delete" scratch files by erasing them.
            // A zero-byte overwrite is almost never intended by this profile.
            if (name === "write" && !input.content?.trim() && fs.existsSync(file) && fs.statSync(file).size)
                return stop("Refusing to replace a nonempty file with blank text.");
            if (input.path !== undefined) input.path = file;
            if (name === "read") input.limit = Math.min(input.limit ?? 180, 180);
            if (name === "grep" || name === "find" || name === "ls") input.limit = Math.min(input.limit ?? 60, 60);
            if (writing && !saved.has(file)) {
                if (fs.existsSync(file)) {
                    const stat = fs.statSync(file);
                    if (!stat.isFile() || stat.size > 8*1024*1024)
                        return stop("Cannot back up this path. Choose a regular file up to 8 MiB.");
                    if (!archive) {
                        archive = path.join(process.env.PI_CODING_AGENT_DIR, "backups", Date.now()+"-"+randomUUID().slice(0,8));
                        fs.mkdirSync(archive, {recursive:true});
                        fs.writeFileSync(path.join(archive,"project.txt"),root);
                        process.stderr.write("[Warp] Before edits: " + archive + "\n");
                    }
                    const dest = path.join(archive, "files", rel);
                    fs.mkdirSync(path.dirname(dest), {recursive:true});
                    fs.copyFileSync(file, dest, fs.constants.COPYFILE_EXCL);
                }
                saved.add(file);
            }
            if (ctx.hasUI) ctx.ui.setStatus("warp", (plan ? "Plan" : "Build")+" · "+count+"/"+max+" calls");
        } catch (error) {
            return stop(error.message);
        }
    });
    pi.on("tool_result", (event, ctx) => {
        let content = event.content;
        if (changes.has(event.toolName) && !event.isError) {
            let note;
            try {
                const {file} = projectPath(ctx.cwd, event.input.path, true);
                note = syntaxFeedback(file);
            } catch { note = "Syntax check unavailable."; }
            if (note) content = [...content,{type:"text",text:"[Warp] "+note}];
        } else if (readOnly.has(event.toolName) && !event.isError) {
            const text = content.filter(p => p.type === "text").map(p => p.text).join("\n");
            if (text.length > 9000 || content.some(p => p.type !== "text")) {
                content = [{type:"text",text:text.slice(0,9000)+"\n[Warp: clipped or non-text result. Narrow the search or use read with offset and limit.]"}];
            }
        }
        if (browser && count <= max && max - count <= 3) {
            const note = max === count ? "No more calls. Summarize progress and outstanding work now." :
                (max-count)+" calls left. Prioritize essential changes and finish.";
            content = [...content,{type:"text",text:"[Warp] "+note}];
        }
        if (content !== event.content) return {content};
    });
}
