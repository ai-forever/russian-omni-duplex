"""Local Qwen inference with text prefix caching and optional images."""

import json

from .transport import Transport


def render(messages, tools):
    rows = []
    for msg in messages:
        role, content = msg["role"], msg.get("content") or ""
        if role == "system" and tools:
            schemas = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
            content += (
                "\n# Tools\n<tools>\n" + schemas + "\n</tools>\n"
                "For each function call return <tool_call>\n"
                '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
            )
        if role == "tool":
            role, content = "user", "<tool_response>\n" + content + "\n</tool_response>"
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            data = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
            content += "<tool_call>\n" + json.dumps(data, ensure_ascii=False) + "\n</tool_call>"
        rows.append({"role": role, "content": content})
    if any(isinstance(row["content"], list) for row in rows):
        return "/chat/completions", {"messages": rows}
    prompt = "".join(f"<|im_start|>{row['role']}\n{row['content']}<|im_end|>\n" for row in rows)
    return "/completions", {"prompt": prompt + "<|im_start|>assistant\n"}


class VLLM(Transport):
    def warm(self, messages, tools):
        path, body = render(messages, tools)
        with self.request(path, {**body, "max_tokens": 1, "temperature": 0}, stream=False):
            pass

    def stream(self, messages, tools, cancelled):
        path, body = render(messages, tools)
        body.update(
            max_tokens=240,
            temperature=0.7,
            top_k=30,
            stop=["<|im_end|>", "<|im_start|>", "\nuser", "\nassistant"],
        )
        if tools:
            body["skip_special_tokens"] = False
        pending = ""
        tag = "<tool_call>"
        finish = None
        has_calls = False
        for choice in self.events(path, body, cancelled):
            finish = choice.get("finish_reason") or finish
            text = choice.get("text") or (choice.get("delta") or {}).get("content") or ""
            pending += text
            while pending:
                prefix, marker, rest = pending.partition(tag)
                if not marker:
                    # A split opening tag must not reach speech.
                    i = pending.rfind("<")
                    if i >= 0 and tag.startswith(pending[i:]):
                        if i:
                            yield pending[:i]
                        pending = pending[i:]
                    else:
                        yield pending
                        pending = ""
                    break
                if prefix:
                    yield prefix
                raw, end, tail = rest.partition("</tool_call>")
                if not end:
                    pending = tag + rest
                    break
                call = json.loads(raw)
                if not isinstance(call, dict):
                    raise ValueError("Invalid tool call")
                has_calls = True
                yield call
                pending = tail
        # The client executes the batch only once the entire stream has succeeded.
        if not cancelled() and (
            pending or (has_calls and finish not in (None, "stop", "tool_calls"))
        ):
            raise ValueError("Truncated tool call")
