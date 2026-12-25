#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF BPE encoder sidecar for glm53-8bit-http.
Includes a 256-entry Turn-Boundary LRU Cache so warm multi-turn / repeated prompts tokenize in <0.5 ms.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import PreTrainedTokenizerFast


class LruTokenCache:
    def __init__(self, cap: int = 256, max_total_tokens: int = 2_000_000):
        self.cap = cap
        self.max_total_tokens = max_total_tokens
        self.total_tokens = 0
        self.d: OrderedDict[str, list[int]] = OrderedDict()

    def get(self, key: str):
        v = self.d.get(key)
        if v is not None:
            self.d.move_to_end(key)
        return v

    def put(self, key: str, val: list[int]):
        n = len(val)
        if n > self.max_total_tokens:
            return
        old = self.d.pop(key, None)
        if old is not None:
            self.total_tokens -= len(old)
        self.d[key] = val
        self.total_tokens += n
        self.d.move_to_end(key)
        while len(self.d) > self.cap or self.total_tokens > self.max_total_tokens:
            _, evicted = self.d.popitem(last=False)
            self.total_tokens -= len(evicted)


def main():
    model_dir = Path(sys.argv[1])
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(model_dir / "tokenizer.json"),
        chat_template=(model_dir / "chat_template.jinja").read_text(),
    )
    full_cache = LruTokenCache(256)
    prefix_cache = LruTokenCache(256)

    def encode_with_lru(rendered: str, split_marker: str = "") -> list[int]:
        hit = full_cache.get(rendered)
        if hit is not None:
            return hit
        if split_marker:
            idx = rendered.rfind(split_marker)
            if idx > 128:
                pref = rendered[:idx]
                suff = rendered[idx:]
                phit = prefix_cache.get(pref)
                if phit is not None:
                    ids = phit + tok.encode(suff, add_special_tokens=False)
                    full_cache.put(rendered, ids)
                    return ids
                pids = tok.encode(pref, add_special_tokens=False)
                prefix_cache.put(pref, pids)
                ids = pids + tok.encode(suff, add_special_tokens=False)
                full_cache.put(rendered, ids)
                return ids
        ids = tok.encode(rendered, add_special_tokens=False)
        full_cache.put(rendered, ids)
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                prompt = str(prompt)
                cache_key = "COMP::" + prompt
                ids = full_cache.get(cache_key)
                if ids is None:
                    add_spec = not prompt.startswith("[gMASK]")
                    ids = tok.encode(prompt, add_special_tokens=add_spec)
                    full_cache.put(cache_key, ids)
                stop = body.get("stop") or []
                if isinstance(stop, str):
                    stop = [stop]
                out = {
                    "in_thinking": False,
                    "stream": bool(body.get("stream", False)),
                    "max_tokens": int(body.get("max_tokens") or 256),
                    "temperature": float(body.get("temperature", 0.0) or 0.0),
                    "top_p": float(body.get("top_p", 1.0) or 1.0),
                    "top_k": int(body.get("top_k", 0) or 0),
                    "seed": body.get("seed"),
                    "ids": ids,
                    "stop": stop,
                }
                sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
                sys.stdout.flush()
                continue

            messages = list(body.get("messages", []))
            if endpoint == "anthropic":
                sys_prompt = body.get("system")
                if sys_prompt:
                    if isinstance(sys_prompt, list):
                        sys_text = "\n".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
                    else:
                        sys_text = str(sys_prompt)
                    messages = [{"role": "system", "content": sys_text}] + messages
            ct_kwargs = body.get("chat_template_kwargs") or {}
            enable_thinking = ct_kwargs.get("enable_thinking", body.get("enable_thinking", True))
            reasoning_effort = ct_kwargs.get("reasoning_effort", body.get("reasoning_effort", "max"))
            if isinstance(reasoning_effort, str) and reasoning_effort.lower() == "none":
                enable_thinking = False
            if isinstance(body.get("thinking"), dict):
                t_type = body["thinking"].get("type", "enabled")
                if t_type == "disabled":
                    enable_thinking = False
                elif t_type == "enabled":
                    enable_thinking = True

            tpl_kwargs = {}
            if reasoning_effort in ("low", "high", "max"):
                tpl_kwargs["reasoning_effort"] = reasoning_effort
            tools = body.get("tools")
            if tools:
                tpl_kwargs["tools"] = tools

            norm_msgs = []
            for m in messages:
                role = m.get("role", "user")
                content = m.get("content", "")
                if content is None:
                    content = ""
                elif isinstance(content, list):
                    parts = []
                    for p in content:
                        if isinstance(p, str):
                            parts.append(p)
                        elif isinstance(p, dict) and p.get("type") == "text":
                            parts.append(p.get("text", ""))
                    content = "".join(parts)
                nm = {"role": role, "content": content}
                if m.get("tool_calls"):
                    norm_tcs = []
                    for tc in m["tool_calls"]:
                        if not isinstance(tc, dict):
                            continue
                        tc_copy = dict(tc)
                        fn = tc_copy.get("function")
                        if isinstance(fn, dict):
                            fn_copy = dict(fn)
                            args = fn_copy.get("arguments")
                            if isinstance(args, str):
                                try:
                                    fn_copy["arguments"] = json.loads(args)
                                except Exception:
                                    fn_copy["arguments"] = {}
                            elif args is None:
                                fn_copy["arguments"] = {}
                            tc_copy["function"] = fn_copy
                        norm_tcs.append(tc_copy)
                    nm["tool_calls"] = norm_tcs
                if m.get("tool_call_id") is not None:
                    nm["tool_call_id"] = m["tool_call_id"]
                if m.get("name") is not None:
                    nm["name"] = m["name"]
                if isinstance(m.get("reasoning_content"), str):
                    nm["reasoning_content"] = m["reasoning_content"]
                norm_msgs.append(nm)

            rendered = tok.apply_chat_template(
                norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs
            )
            in_thinking = True
            if enable_thinking is False:
                if rendered.endswith("<think>"):
                    rendered = rendered + "</think>"
                in_thinking = False
            ids = encode_with_lru(rendered, split_marker="<|user|>")
            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            out = {
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024),
                "temperature": float(body.get("temperature", 0.0) or 0.0),
                "top_p": float(body.get("top_p", 1.0) or 1.0),
                "top_k": int(body.get("top_k", 0) or 0),
                "seed": body.get("seed"),
                "ids": ids,
                "stop": stop,
            }
            sys.stdout.write(json.dumps(out, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
