"""Stateless, text-only Responses translation for local coding clients."""

import json
import time
import uuid

import chat


def as_chat(body):
    if body.get("previous_response_id"):
        raise ValueError("Send full input history instead of previous_response_id")
    messages = []
    if body.get("instructions"):
        messages.append({"role": "system", "content": body["instructions"]})
    items = body["input"]
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    custom = set()
    tools = []
    for t in body.get("tools", []):
        if t["type"] == "function":
            f = {
                k: v for k, v in t.items() if k in ("name", "description", "parameters")
            }
        elif t["type"] == "custom" and t["name"] == "apply_patch":
            custom.add(t["name"])
            f = {
                "name": t["name"],
                "description": "Edit files with a patch. Example input:\n*** Begin Patch\n*** Update File: file.py\n@@\n-old line\n+new line\n*** End Patch",
                "parameters": {
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
                },
            }
        else:
            continue
        tools.append({"type": "function", "function": f})
    for item in items:
        kind = item.get("type", "message")
        if kind == "message":
            content = item["content"]
            if isinstance(content, list):
                if any(
                    c.get("type") not in ("input_text", "output_text", "text")
                    for c in content
                ):
                    raise ValueError("Only text messages supported")
                content = "\n".join(c["text"] for c in content)
            messages.append({"role": item["role"], "content": content})
        elif kind in ("function_call", "custom_tool_call"):
            args = (
                item["arguments"]
                if kind == "function_call"
                else json.dumps({"input": item["input"]})
            )
            # The Responses wire format splits text and calls into separate
            # items, even for just the newlines after </think>. They belong
            # to the same generated assistant turn in the native template.
            if not messages or messages[-1]["role"] != "assistant":
                messages.append({"role": "assistant"})
            messages[-1].setdefault("tool_calls", []).append(
                {
                    "id": item["call_id"],
                    "type": "function",
                    "function": {"name": item["name"], "arguments": args},
                }
            )
        elif kind in ("function_call_output", "custom_tool_call_output"):
            result = item["output"]
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": item["call_id"],
                    "content": result
                    if isinstance(result, str)
                    else chat.compact(result),
                }
            )
        elif kind != "reasoning":
            raise ValueError("Unsupported Responses item " + kind)
    return {
        "model": body.get("model"),
        "messages": messages,
        "tools": tools,
        "stream": body.get("stream", False),
        "max_tokens": body.get("max_output_tokens"),
        "tool_choice": body.get("tool_choice", "auto"),
    }, custom


class Response:
    def __init__(self, model, custom, sse):
        self.custom = custom
        self.send = sse
        self.data = {
            "id": "resp_" + uuid.uuid4().hex,
            "object": "response",
            "model": model,
            "status": "in_progress",
            "created_at": int(time.time()),
            "output": [],
            "error": None,
            "incomplete_details": None,
        }
        self.seq = 0
        self.message = None

    def event(self, kind, **kwargs):
        if self.send:
            self.send(dict(type="response." + kind, sequence_number=self.seq, **kwargs))
            self.seq += 1

    def text_end(self):
        if self.message:
            msg = self.message
            part = msg["content"][0]
            fields = {"output_index": 0, "content_index": 0, "item_id": msg["id"]}
            self.event("output_text.done", text=part["text"], **fields)
            self.event("content_part.done", part=part, **fields)
            msg["status"] = "completed"
            self.event("output_item.done", output_index=0, item=msg)
            self.message = None

    def emit(self, delta):
        output = self.data["output"]
        if delta.get("content"):
            if not self.message:
                self.message = {
                    "id": "msg_" + uuid.uuid4().hex,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                }
                output.append(self.message)
                self.event("output_item.added", output_index=0, item=self.message)
                self.message["content"].append(
                    {"type": "output_text", "text": "", "annotations": []}
                )
                self.event(
                    "content_part.added",
                    output_index=0,
                    content_index=0,
                    item_id=self.message["id"],
                    part=self.message["content"][0],
                )
            self.message["content"][0]["text"] += delta["content"]
            self.event(
                "output_text.delta",
                output_index=0,
                content_index=0,
                item_id=self.message["id"],
                delta=delta["content"],
            )
        for call in delta.get("tool_calls", []):
            self.text_end()
            f = call["function"]
            custom = f["name"] in self.custom
            value = json.loads(f["arguments"])["input"] if custom else f["arguments"]
            field = "input" if custom else "arguments"
            kind = "custom_tool_call" if custom else "function_call"
            item = {
                "id": ("ctc_" if custom else "fc_") + uuid.uuid4().hex,
                "call_id": call["id"],
                "type": kind,
                "name": f["name"],
                "status": "in_progress",
            }
            index = len(output)
            self.event(
                "output_item.added", output_index=index, item={**item, field: ""}
            )
            self.event(
                kind + "_" + field + ".delta",
                output_index=index,
                item_id=item["id"],
                delta=value,
            )
            item[field] = value
            item["status"] = "completed"
            output.append(item)
            self.event(
                kind + "_" + field + ".done",
                output_index=index,
                item_id=item["id"],
                **{field: value},
            )
            self.event("output_item.done", output_index=index, item=item)

    def finish(self, reason, usage):
        self.text_end()
        self.data["usage"] = {
            "input_tokens": usage["prompt_tokens"],
            "output_tokens": usage["completion_tokens"],
            "input_tokens_details": usage["prompt_tokens_details"],
            "output_tokens_details": usage.get(
                "completion_tokens_details", {"reasoning_tokens": 0}
            ),
            "total_tokens": usage["total_tokens"],
        }
        self.data["status"] = "incomplete" if reason == "length" else "completed"
        if reason == "length":
            self.data["incomplete_details"] = {"reason": "max_output_tokens"}
        self.event(self.data["status"], response=self.data)
        return self.data
