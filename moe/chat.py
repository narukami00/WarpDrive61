"""Translate text chat and OpenAI tool messages to the coder's chat envelope."""

import json
import re
import uuid

START = "\x01S"
END = "\x01E\n"
ASSISTANT = START + "assistant\n\x01T\n\n\x01F\n\n"
NAME = re.compile(r"[\w.-]{1,128}")
CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def clean(s):
    if not isinstance(s, str):
        raise TypeError("Expected text")
    return s.replace("\x01", "\ufffd")


def content(value):
    if isinstance(value, list):
        if any(p.get("type") != "text" for p in value):
            raise ValueError("Only text input is supported")
        return "\n".join(clean(p["text"]) for p in value)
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
    messages = body["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a nonempty list")
    assistant, think = (Q4_ASSISTANT, Q4_THINK) if qwen4 else (ASSISTANT, THINK)
    parts = []
    preamble = ""
    if qwen4:
        effort = "high" if thinking(body) else "off"
        preamble = f"Reasoning effort is set to {effort}."
    if tools:
        instructions = (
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
        preamble += ("\n\n" if preamble else "") + clean(instructions)
    if preamble:
        parts.append(START + "system\n" + preamble + END)
    for m in messages:
        role = m["role"]
        text = content(m.get("content"))
        if role in ("system", "developer", "user"):
            parts.append(
                START + ("user" if role == "user" else "system") + "\n" + text + END
            )
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            saved_thought = ""
            if calls:
                key = compact(calls)
                saved_thought, raw = prior.get(key, ("", None)) if prior else ("", None)
                if raw and text and not raw.startswith(text + "\x01C"):
                    saved_thought, raw = "", None
                text = raw or (text + "\n".join(map(format_call, calls)))
            prefix = assistant
            if m.get("reasoning_content") or saved_thought:
                prefix = (
                    think + clean(m.get("reasoning_content") or saved_thought) + "\x01F"
                )
            parts.append(prefix + text + END)
        elif role == "tool":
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
        return "".join(parts).removesuffix(END)
    return "".join(parts) + (think if thinking(body) else assistant)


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
    for block in CALL.findall(raw):
        if block.startswith("{"):
            obj = json.loads(block)
            name, args = obj["name"], obj["arguments"]
        else:
            match = re.fullmatch(
                r"<function=([\w.-]+)>\s*(.*?)\s*</function>", block, re.DOTALL
            )
            if not match:
                raise ValueError("Malformed tool call")
            name, params = match.groups()
            args = {}
            pattern = re.compile(r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL)
            if pattern.sub("", params).strip():
                raise ValueError("Malformed function arguments")
            props = tools.get(name, {}).get("parameters", {}).get("properties", {})
            for k, value in pattern.findall(params):
                value = value.removeprefix("\n").removesuffix("\n")
                kind = props.get(k, {}).get("type")
                if kind in ("number", "integer", "object", "array", "boolean"):
                    value = json.loads(value)
                args[k] = value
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
