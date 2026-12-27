"""Translate text chat and OpenAI tool messages to the coder's chat envelope."""

import json
import re
import uuid

START = "\x01S"
END = "\x01E\n"
VISION_START = "\x01V"
VISION_END = "\x01W"
ASSISTANT = START + "assistant\n\x01T\n\n\x01F\n\n"
NAME = re.compile(r"[\w.-]{1,128}")
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def calls_key(calls):
    norm = []
    for c in calls:
        f = c["function"]
        args = f["arguments"]
        if isinstance(args, str):
            args = json.loads(args)
        if not isinstance(args, dict) or not NAME.fullmatch(f["name"]):
            raise ValueError("Invalid tool history")
        norm.append(
            {
                "id": str(c.get("id") or ""),
                "name": f["name"],
                "arguments": args,
            }
        )
    return json.dumps(
        norm, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False
    )


def single_call_only(body):
    flag = body.get("parallel_tool_calls", True)
    if flag is None:
        return False
    if not isinstance(flag, bool):
        raise TypeError("parallel_tool_calls must be boolean")
    return not flag


def clean(s):
    if not isinstance(s, str):
        raise TypeError("Expected text")
    return s.replace("\x01", "\ufffd")


def content(value, *, image_encoder=None, blobs=None):
    if isinstance(value, list):
        if image_encoder is None:
            if any(p.get("type") != "text" for p in value):
                raise ValueError("Only text input is supported")
            return "\n".join(clean(p["text"]) for p in value)
        out = []
        for p in value:
            kind = p.get("type")
            if kind == "text":
                text = clean(p["text"])
                if out and not out[-1].endswith(VISION_END):
                    out.append("\n")
                out.append(text)
            elif kind in ("image_url", "image"):
                if kind == "image_url":
                    raw = p.get("image_url")
                    url = raw.get("url") if isinstance(raw, dict) else raw
                else:
                    mime = p.get("mimeType") or p.get("mime_type") or "image/png"
                    url = f"data:{mime};base64,{p['data']}"
                if not isinstance(url, str) or not url:
                    raise ValueError("Invalid image_url content block")
                emb, nx, ny, sha = image_encoder(url)
                if blobs is not None:
                    blobs.append((sha, nx, ny, emb))
                out.append(f"{VISION_START}\x01I{sha},{nx},{ny};{VISION_END}")
            else:
                raise ValueError(f"Unsupported content part type: {kind}")
        return "".join(out)
    return "" if value is None else clean(value)


def tools_for(body):
    choice = body.get("tool_choice", "auto")
    if choice == "none":
        return {}
    tools = {}
    for t in body.get("tools") or []:
        f = t["function"]
        if t["type"] != "function" or not NAME.fullmatch(f["name"]):
            raise ValueError("Invalid function definition")
        tools[f["name"]] = f
    if isinstance(choice, dict):
        name = choice["function"]["name"]
        if name not in tools:
            raise ValueError("Unknown function")
        return {name: tools[name]}
    if choice not in ("auto", "required", None) or (choice == "required" and not tools):
        raise ValueError("Invalid tool_choice")
    return tools


def format_call(c):
    f = c["function"]
    args = f["arguments"]
    if isinstance(args, str):
        args = json.loads(args)
    if not isinstance(args, dict) or not NAME.fullmatch(f["name"]):
        raise ValueError("Invalid tool history")
    params = "".join(
        "<parameter="
        + k
        + ">\n"
        + (v if isinstance(v, str) else compact(v))
        + "\n</parameter>\n"
        for k, v in args.items()
    )
    return (
        "\x01C\n"
        + clean("<function=" + f["name"] + ">\n" + params + "</function>")
        + "\n\x01D"
    )


THINK = START + "assistant\n\x01T\n"


def thinking(body):
    flag = body.get("enable_thinking", False)
    if not isinstance(flag, bool):
        raise TypeError("enable_thinking must be boolean")
    return flag


Q4_THINK = START + "assistant\n\x01T"
Q4_ASSISTANT = Q4_THINK + "\x01F"


def prompt(body, tools, prior=None, *, qwen4=False):
    text, _ = prompt_mm(body, tools, prior, qwen4=qwen4, image_encoder=None)
    return text


def prompt_mm(body, tools, prior=None, *, qwen4=False, image_encoder=None):
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    single_only = single_call_only(body)
    assistant, think = (Q4_ASSISTANT, Q4_THINK) if qwen4 else (ASSISTANT, THINK)
    blobs = []
    parts = []
    preamble = ""
    if qwen4:
        effort = "high" if thinking(body) else "off"
        preamble = f"Reasoning effort is set to {effort}."
    if tools:
        if qwen4:
            tool_lines = "\n".join(
                clean(compact({"type": "function", "function": f}))
                for f in tools.values()
            )
            instructions = (
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n"
                + tool_lines
                + "\n</tools>\n\n"
                "If you choose to call a function, use exactly this format:\n"
                "\x01C\n<function={function-name}>\n<parameter={parameter-name}>\n"
                "{parameter-value}\n</parameter>\n</function>\n\x01D"
            )
        else:
            instructions = clean(
                "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
                + "\n".join(
                    compact({"type": "function", "function": f}) for f in tools.values()
                )
                + "\n</tools>\n\nTo call a function output exactly this format with real names and values:\n"
                "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_name>\n"
                "value\n</parameter>\n</function>\n</tool_call>\n"
                "Use one parameter block per argument. Include every required argument. "
                "Do not invent tool results. Wait for the response. When done, answer directly."
            )
        if body.get("tool_choice") not in ("auto", None):
            instructions += " You must call a listed function now."
        if single_only:
            instructions += " Call at most one function per turn. Do not emit multiple <tool_call> blocks in a single response."
        if body.get("_single_call_strict") is True:
            instructions += " STRICT: Output exactly ONE <tool_call> block and stop immediately. Multiple tool calls are forbidden."
        preamble += ("\n\n" if preamble else "") + instructions
    if preamble:
        parts.append(START + "system\n" + preamble + END)
    seen_non_system = False
    i = 0
    while i < len(messages):
        m = messages[i]
        i += 1
        role = m["role"]
        allow_img = image_encoder if (qwen4 and role in ("user", "tool")) else None
        text = content(m.get("content"), image_encoder=allow_img, blobs=blobs)
        if role in ("system", "developer", "user"):
            if role == "user":
                seen_non_system = True
            parts.append(
                START + ("user" if role == "user" else "system") + "\n" + text + END
            )
        elif role == "assistant":
            seen_non_system = True
            calls = m.get("tool_calls") or []
            saved_thought = ""
            if calls:
                if prior:
                    hit = prior.get(calls_key(calls))
                    if hit is None:
                        hit = prior.get(compact(calls))
                    saved_thought, raw = hit if hit is not None else ("", None)
                else:
                    saved_thought, raw = "", None
                if raw and text:
                    head, sep, _ = raw.partition("\x01C")
                    if not sep or head.strip() != text.strip():
                        saved_thought, raw = "", None
                text = raw or (text + "\n".join(map(format_call, calls)))
            prefix = assistant
            if m.get("reasoning_content") or saved_thought:
                prefix = (
                    think + clean(m.get("reasoning_content") or saved_thought) + "\x01F"
                )
            parts.append(prefix + text + END)
            if calls:
                tool_msgs = []
                while i < len(messages) and messages[i]["role"] == "tool":
                    tool_msgs.append(messages[i])
                    i += 1
                call_ids = [c.get("id") for c in calls]
                seen_call_ids = set()
                for cid in call_ids:
                    if isinstance(cid, str) and cid:
                        if cid in seen_call_ids:
                            raise ValueError("Duplicate assistant tool_call id")
                        seen_call_ids.add(cid)
                tool_ids = []
                for tm in tool_msgs:
                    tid = tm.get("tool_call_id")
                    if tid is not None and (not isinstance(tid, str) or not tid):
                        raise ValueError("Invalid tool_call_id")
                    tool_ids.append(tid)
                if not tool_msgs:
                    if i < len(messages):
                        raise ValueError(
                            "Missing tool results for assistant tool_calls"
                        )
                else:
                    if len(calls) > 1 or any(tid is not None for tid in tool_ids):
                        if any(
                            not isinstance(cid, str) or not cid for cid in call_ids
                        ) or any(tid is None for tid in tool_ids):
                            raise ValueError(
                                "Multi-call tool history requires tool_call_id on every call and tool result"
                            )
                        allowed_ids = set(call_ids)
                        by_id = {}
                        for tm, tid in zip(tool_msgs, tool_ids):
                            if tid not in allowed_ids:
                                raise ValueError(f"Unknown tool_call_id: {tid}")
                            if tid in by_id:
                                raise ValueError(f"Duplicate tool_call_id: {tid}")
                            by_id[tid] = tm
                        if len(by_id) != len(allowed_ids):
                            missing = [cid for cid in call_ids if cid not in by_id]
                            raise ValueError(
                                "Missing tool result for tool_call_id: "
                                + ", ".join(missing)
                            )
                        ordered_tools = [by_id[cid] for cid in call_ids]
                    else:
                        if len(tool_msgs) > 1:
                            raise ValueError(
                                "Too many tool results for single tool call"
                            )
                        ordered_tools = tool_msgs
                    tool_allow_img = image_encoder if qwen4 else None
                    for tm in ordered_tools:
                        role = "tool"
                        text = content(
                            tm.get("content"),
                            image_encoder=tool_allow_img,
                            blobs=blobs,
                        )
                        if qwen4:
                            parts.append(START + "tool\n" + text + "\n" + END)
                        else:
                            parts.append(
                                START + "user\n\x01R\n" + text + "\n\x01Z" + END
                            )
        elif role == "tool":
            if seen_non_system:
                raise ValueError(
                    "Unexpected tool message without preceding assistant tool_calls"
                )
            if qwen4:
                parts.append(START + "tool\n" + text + "\n" + END)
            else:
                parts.append(START + "user\n\x01R\n" + text + "\n\x01Z" + END)
        else:
            raise ValueError("Unsupported message role")
    resume = body.get("continue_final_message", False)
    if not isinstance(resume, bool):
        raise TypeError("continue_final_message must be boolean")
    if resume:
        if tools or thinking(body) or role != "assistant" or calls or not text:
            raise ValueError(
                "Continue requires a final assistant answer, no tools and thinking off"
            )
        return "".join(parts).removesuffix(END), blobs
    return "".join(parts) + (think if thinking(body) else assistant), blobs


def parse_calls(raw, tools):
    # Reject the entire batch before any tool dispatch. A recognizable
    # message lets Work retry once using the existing repair budget.
    try:
        return _parse_calls(raw, tools)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Malformed tool JSON at line {exc.lineno}, column {exc.colno}. No calls ran. Send one valid value per parameter."
        ) from exc


def _parse_calls(raw, tools):
    calls = []
    func_re = re.compile(r"<function=([\w.-]+)>\s*(.*?)\s*</function>", re.DOTALL)
    param_re = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)
    for block in CALL.findall(raw):
        entries = []
        if block.startswith("{"):
            obj = json.loads(block)
            entries.append((obj["name"], obj["arguments"]))
        else:
            found = func_re.findall(block)
            if not found or func_re.sub("", block).strip():
                raise ValueError("Malformed tool call")
            for name, params in found:
                args = {}
                if param_re.sub("", params).strip():
                    raise ValueError("Malformed function arguments")
                props = tools.get(name, {}).get("parameters", {}).get("properties", {})
                for k, value in param_re.findall(params):
                    value = value.removeprefix("\n").removesuffix("\n")
                    spec = props.get(k, {})
                    kind = spec.get("type")
                    if kind == "boolean":
                        low = value.strip().lower()
                        if low in ("true", "false"):
                            value = low == "true"
                        else:
                            try:
                                value = json.loads(value)
                            except json.JSONDecodeError as exc:
                                raise ValueError(
                                    f"Malformed tool JSON at line {exc.lineno}, column {exc.colno} (parameter '{k}', expected boolean). No calls ran. Send one valid value per parameter."
                                ) from exc
                    elif kind in ("number", "integer", "object", "array"):
                        s = value.strip()
                        if (
                            kind == "array"
                            and (spec.get("items") or {}).get("type") == "string"
                            and s
                            and not s.startswith("[")
                            and "\n" not in s
                        ):
                            value = [
                                x.strip().strip("\"'")
                                for x in s.split(",")
                                if x.strip().strip("\"'")
                            ]
                        else:
                            try:
                                value = json.loads(value)
                            except json.JSONDecodeError as exc:
                                raise ValueError(
                                    f"Malformed tool JSON at line {exc.lineno}, column {exc.colno} (parameter '{k}', expected {kind}). No calls ran. Send one valid value per parameter."
                                ) from exc
                    args[k] = value
                entries.append((name, args))
        for name, args in entries:
            if name not in tools or not isinstance(args, dict):
                raise ValueError("Unlisted tool or invalid arguments")
            if not set(tools[name].get("parameters", {}).get("required", [])).issubset(
                args
            ):
                raise ValueError("Missing required function argument")
            calls.append(
                {
                    "id": "call_" + uuid.uuid4().hex[:20],
                    "type": "function",
                    "function": {"name": name, "arguments": compact(args)},
                }
            )
    return calls
