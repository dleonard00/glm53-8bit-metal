#!/usr/bin/env python3
"""
glm53-4bit-metal — Bare-Metal C++20 / Metal 4.1 + NAX Server for zhipu/GLM-5.3-4bit
100% mathematically lossless, stock iogpu.wired_limit_mb=0 safe (3-Bank Split-Queue Residency):
  - Native MLX Affine Q4_g64 + half4 980+ GB/s GEMV + Double-Buffered NAX Prefill
  - Exact MLA (64H, 512+64, traditional interleaved RoPE) + DSA Sparse Indexer (21 full / 57 shared)
  - Embedded 4-bit MTP speculative decoding (greedy + Leviathan/Chen T>0) + Batched c4 MTP
  - Exact Prefix Cache (78L MLA KV + 21L Indexer K + MTP KV)
  - OpenAI /v1/chat/completions + Anthropic /v1/messages + /v1/models + /health + /stats
"""
from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import queue
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import PreTrainedTokenizerFast

EOS_IDS = {154820, 154827, 154829}
THINK_START_ID = 154841
THINK_END_ID = 154842


class Glm53Native:
    def __init__(self, dylib_path: str):
        lib = ctypes.CDLL(dylib_path)
        self.lib = lib
        lib.glm53_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint16, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
        lib.glm53_create.restype = ctypes.c_void_p
        lib.glm53_destroy.argtypes = [ctypes.c_void_p]
        lib.glm53_prefill.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
            ctypes.c_float, ctypes.c_float, ctypes.c_int32, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.glm53_prefill.restype = ctypes.c_int32
        lib.glm53_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.glm53_save_prefix.restype = None
        lib.glm53_decode_step.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int
        ]
        lib.glm53_decode_step.restype = ctypes.c_int
        lib.glm53_decode_batch_mtp.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int)
        ]
        lib.glm53_decode_batch_mtp.restype = ctypes.c_int
        lib.glm53_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        lib.glm53_reset_stats.argtypes = [ctypes.c_void_p]
        lib.glm53_reset_stats.restype = None
        lib.glm53_has_mtp.argtypes = [ctypes.c_void_p]
        lib.glm53_has_mtp.restype = ctypes.c_int


@dataclass
class GenRequest:
    req_id: str
    prompt_ids: List[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    seed: int
    stop_strings: List[str]
    in_thinking: bool
    loop: asyncio.AbstractEventLoop
    out_q: asyncio.Queue
    cancelled: bool = False


@dataclass
class ActiveSlot:
    slot_id: int
    req: GenRequest
    prompt_tokens: int
    cached_tokens: int
    gen_tokens: int = 0
    in_think: bool = True


class EngineWorker:
    def __init__(self, native: Glm53Native, handle: int, max_slots: int = 4, mtp_k: int = 2):
        self.native = native
        self.handle = handle
        self.max_slots = max_slots
        self.mtp_k = mtp_k
        self.pending: "queue.Queue[Optional[GenRequest]]" = queue.Queue()
        self.active: Dict[int, ActiveSlot] = {}
        self.free_slots: List[int] = list(range(max_slots))
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="glm53-gpu-worker", daemon=True)
        self._thread.start()

    def submit(self, req: GenRequest):
        self.pending.put(req)

    def shutdown(self):
        self._stop = True
        self.pending.put(None)
        self._thread.join(timeout=5.0)

    def _emit(self, slot: ActiveSlot, ev: str, kind: str, payload: Any):
        slot.req.loop.call_soon_threadsafe(
            slot.req.out_q.put_nowait,
            (ev, kind, payload, slot.prompt_tokens, slot.cached_tokens, slot.gen_tokens),
        )

    def _handle_tokens(self, slot: ActiveSlot, toks: List[int]) -> bool:
        """Process emitted tokens; return True if request finished."""
        for t in toks:
            if slot.req.cancelled:
                self._emit(slot, "done", "stop", "")
                return True
            if t in EOS_IDS:
                self._emit(slot, "done", "stop", "")
                return True
            slot.gen_tokens += 1
            if t == THINK_END_ID and slot.in_think:
                slot.in_think = False
                self._emit(slot, "think_end", "content", "")
            elif t == THINK_START_ID:
                slot.in_think = True
            else:
                kind = "reasoning" if slot.in_think else "content"
                self._emit(slot, "tok", kind, int(t))
            if slot.gen_tokens >= slot.req.max_tokens:
                self._emit(slot, "done", "length", "")
                return True
        return False

    def _admit_pending(self):
        while self.free_slots:
            try:
                req = self.pending.get_nowait() if self.active else self.pending.get(timeout=0.05)
            except queue.Empty:
                break
            if req is None:
                self._stop = True
                return
            if req.cancelled:
                continue
            sid = self.free_slots.pop(0)
            n = len(req.prompt_ids)
            arr = (ctypes.c_int32 * n)(*req.prompt_ids)
            cached = ctypes.c_uint32(0)
            first_tok = self.native.lib.glm53_prefill(
                self.handle, sid, arr, n,
                ctypes.c_float(req.temperature), ctypes.c_float(req.top_p),
                ctypes.c_int32(req.top_k), ctypes.c_uint64(req.seed),
                ctypes.byref(cached),
            )
            slot = ActiveSlot(
                slot_id=sid, req=req, prompt_tokens=n, cached_tokens=int(cached.value),
                gen_tokens=0, in_think=req.in_thinking,
            )
            if first_tok < 0:
                self._emit(slot, "done", "stop", "")
                self.free_slots.append(sid)
                continue
            if self._handle_tokens(slot, [int(first_tok)]):
                self.native.lib.glm53_save_prefix(self.handle, sid)
                self.free_slots.append(sid)
            else:
                self.native.lib.glm53_save_prefix(self.handle, sid)
                self.active[sid] = slot

    def _run(self):
        out_buf = (ctypes.c_int32 * 8)()
        batch_slots = (ctypes.c_uint32 * 4)()
        batch_toks = (ctypes.c_int32 * 16)()
        batch_cnts = (ctypes.c_int * 4)()

        while not self._stop:
            self._admit_pending()
            if not self.active:
                continue

            # Cancel any dropped streams immediately
            done_ids = []
            for sid, sl in self.active.items():
                if sl.req.cancelled:
                    self._emit(sl, "done", "stop", "")
                    done_ids.append(sid)
            for sid in done_ids:
                del self.active[sid]
                self.free_slots.append(sid)
            if not self.active:
                continue

            if len(self.active) == 1:
                sid, sl = next(iter(self.active.items()))
                rem = sl.req.max_tokens - sl.gen_tokens
                n_em = self.native.lib.glm53_decode_step(self.handle, sid, out_buf, min(rem, 8), -1)
                if n_em <= 0 or self._handle_tokens(sl, [int(out_buf[i]) for i in range(n_em)]):
                    del self.active[sid]
                    self.free_slots.append(sid)
            else:
                sids = sorted(self.active.keys())
                n_act = len(sids)
                for i, sid in enumerate(sids):
                    batch_slots[i] = sid
                rc = self.native.lib.glm53_decode_batch_mtp(self.handle, batch_slots, n_act, batch_toks, batch_cnts)
                if rc != 0:
                    for sid in sids:
                        self._emit(self.active[sid], "done", "stop", "")
                        del self.active[sid]
                        self.free_slots.append(sid)
                    continue
                for i, sid in enumerate(sids):
                    sl = self.active[sid]
                    cnt = int(batch_cnts[i])
                    toks = [int(batch_toks[4 * i + j]) for j in range(cnt)]
                    if self._handle_tokens(sl, toks):
                        del self.active[sid]
                        self.free_slots.append(sid)


app = FastAPI(title="glm53-8bit-metal")
NATIVE: Optional[Glm53Native] = None
HANDLE: Optional[int] = None
WORKER: Optional[EngineWorker] = None
TOKENIZER: Optional[PreTrainedTokenizerFast] = None
MODEL_NAME: str = "GLM-5.3-4bit"


def render_prompt(messages: List[Dict[str, Any]], body: Dict[str, Any]) -> Tuple[List[int], bool]:
    # Support reasoning_effort ('low'|'high'|'max') and enable_thinking (bool)
    ct_kwargs = body.get("chat_template_kwargs") or {}
    enable_thinking = ct_kwargs.get("enable_thinking", body.get("enable_thinking", True))
    reasoning_effort = ct_kwargs.get("reasoning_effort", body.get("reasoning_effort", "max"))
    if isinstance(body.get("thinking"), dict):
        t_type = body["thinking"].get("type", "enabled")
        if t_type == "disabled":
            enable_thinking = False
        elif t_type == "enabled":
            enable_thinking = True

    tpl_kwargs: Dict[str, Any] = {}
    if reasoning_effort in ("low", "high", "max"):
        tpl_kwargs["reasoning_effort"] = reasoning_effort
    tools = body.get("tools")
    if tools:
        tpl_kwargs["tools"] = tools

    # Normalize Anthropic/OpenAI content lists to strings
    norm_msgs = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict) and p.get("type") == "text":
                    parts.append(p.get("text", ""))
            content = "".join(parts)
        norm_msgs.append({"role": role, "content": content})

    rendered = TOKENIZER.apply_chat_template(norm_msgs, tokenize=False, add_generation_prompt=True, **tpl_kwargs)
    in_thinking = True
    if enable_thinking is False:
        if rendered.endswith("<think>"):
            rendered = rendered + "</think>"
        in_thinking = False
    ids = TOKENIZER.encode(rendered, add_special_tokens=False)
    return ids, in_thinking


@app.get("/health")
async def health():
    s = (ctypes.c_uint64 * 6)()
    if NATIVE and HANDLE:
        NATIVE.lib.glm53_get_stats(HANDLE, s)
    steps, toks, drafted, acc, phits, psaved = [int(s[i]) for i in range(6)]
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "engine": "glm53-8bit-metal",
        "steps": steps,
        "tokens": toks,
        "mtp_accept_pct": round(100.0 * acc / drafted, 1) if drafted else 0.0,
        "mtp_mean_emit": round(toks / steps, 2) if steps else 1.0,
        "prefix_hits": phits,
        "prefix_saved_tokens": psaved,
    }


@app.get("/stats")
async def stats():
    return await health()


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": MODEL_NAME,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "glm53-8bit-metal",
        }],
    }


async def _iter_decoded(out_q: asyncio.Queue, stop_strings: List[str], gen_req: GenRequest):
    seg_ids: List[int] = []
    prev_text = ""
    while True:
        ev, kind, payload, pt, ct, gt = await out_q.get()
        if ev == "think_end":
            seg_ids.clear()
            prev_text = ""
            continue
        if ev == "tok":
            seg_ids.append(int(payload))
            full = TOKENIZER.decode(seg_ids, skip_special_tokens=False)
            delta = full[len(prev_text):]
            if delta and not delta.endswith("\ufffd"):
                prev_text = full
                yield ("delta", kind, delta, pt, ct, gt)
            if stop_strings and kind == "content":
                for st in stop_strings:
                    if st and full.endswith(st):
                        gen_req.cancelled = True
                        yield ("done", "stop", "", pt, ct, gt)
                        return
        elif ev == "done":
            if seg_ids:
                full = TOKENIZER.decode(seg_ids, skip_special_tokens=False)
                delta = full[len(prev_text):]
                if delta:
                    yield ("delta", "content", delta, pt, ct, gt)
            yield ("done", kind, "", pt, ct, gt)
            return


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    messages = body.get("messages", [])
    if not messages:
        raise HTTPException(status_code=400, detail="messages required")
    stream = bool(body.get("stream", False))
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 1024)
    temperature = float(body.get("temperature", 0.0) or 0.0)
    top_p = float(body.get("top_p", 1.0) or 1.0)
    top_k = int(body.get("top_k", 0) or 0)
    seed = int(body.get("seed", int(time.time_ns() & 0xFFFFFFFF)) if temperature > 0 else 42)
    stop = body.get("stop") or []
    if isinstance(stop, str):
        stop = [stop]

    prompt_ids, in_thinking = render_prompt(messages, body)
    req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()

    gen_req = GenRequest(
        req_id=req_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
        stop_strings=stop, in_thinking=in_thinking, loop=loop, out_q=out_q,
    )
    WORKER.submit(gen_req)

    if stream:
        async def sse_gen():
            try:
                first = True
                async for ev, kind, delta, pt, ct, gt in _iter_decoded(out_q, stop, gen_req):
                    if ev == "delta":
                        d_obj: Dict[str, Any] = {}
                        if first:
                            d_obj["role"] = "assistant"
                            first = False
                        if kind == "reasoning":
                            d_obj["reasoning_content"] = delta
                        else:
                            d_obj["content"] = delta
                        chunk = {
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": MODEL_NAME,
                            "choices": [{"index": 0, "delta": d_obj, "finish_reason": None}],
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                    elif ev == "done":
                        chunk = {
                            "id": req_id, "object": "chat.completion.chunk",
                            "created": created, "model": MODEL_NAME,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": kind}],
                            "usage": {
                                "prompt_tokens": pt, "completion_tokens": gt, "total_tokens": pt + gt,
                                "prompt_tokens_details": {"cached_tokens": ct},
                            },
                        }
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            except asyncio.CancelledError:
                gen_req.cancelled = True
                raise
        return StreamingResponse(sse_gen(), media_type="text/event-stream")

    r_parts: List[str] = []
    c_parts: List[str] = []
    finish_reason = "length"
    pt = ct = gt = 0
    async for ev, kind, delta, pt, ct, gt in _iter_decoded(out_q, stop, gen_req):
        if ev == "delta":
            (r_parts if kind == "reasoning" else c_parts).append(delta)
        elif ev == "done":
            finish_reason = kind
            break
    msg: Dict[str, Any] = {"role": "assistant", "content": "".join(c_parts)}
    if r_parts:
        msg["reasoning_content"] = "".join(r_parts)
    return JSONResponse({
        "id": req_id, "object": "chat.completion", "created": created, "model": MODEL_NAME,
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": pt, "completion_tokens": gt, "total_tokens": pt + gt,
            "prompt_tokens_details": {"cached_tokens": ct},
        },
    })


@app.post("/v1/messages")
async def anthropic_messages(request: Request):
    body = await request.json()
    messages = list(body.get("messages", []))
    sys_prompt = body.get("system")
    if sys_prompt:
        if isinstance(sys_prompt, list):
            sys_text = "\n".join(p.get("text", "") for p in sys_prompt if isinstance(p, dict))
        else:
            sys_text = str(sys_prompt)
        messages = [{"role": "system", "content": sys_text}] + messages
    max_tokens = int(body.get("max_tokens", 1024))
    temperature = float(body.get("temperature", 0.0) or 0.0)
    top_p = float(body.get("top_p", 1.0) or 1.0)
    top_k = int(body.get("top_k", 0) or 0)
    stop = body.get("stop_sequences") or []
    stream = bool(body.get("stream", False))

    prompt_ids, in_thinking = render_prompt(messages, body)
    msg_id = f"msg_{uuid.uuid4().hex[:16]}"
    loop = asyncio.get_running_loop()
    out_q: asyncio.Queue = asyncio.Queue()

    gen_req = GenRequest(
        req_id=msg_id, prompt_ids=prompt_ids, max_tokens=max_tokens,
        temperature=temperature, top_p=top_p, top_k=top_k,
        seed=42 if temperature <= 0 else int(time.time_ns() & 0xFFFFFFFF),
        stop_strings=stop, in_thinking=in_thinking, loop=loop, out_q=out_q,
    )
    WORKER.submit(gen_req)

    if not stream:
        r_parts, c_parts = [], []
        pt = ct = gt = 0
        reason = "max_tokens"
        async for ev, kind, delta, pt, ct, gt in _iter_decoded(out_q, stop, gen_req):
            if ev == "delta":
                (r_parts if kind == "reasoning" else c_parts).append(delta)
            elif ev == "done":
                reason = "end_turn" if kind == "stop" else "max_tokens"
                break
        blocks = []
        if r_parts:
            blocks.append({"type": "thinking", "thinking": "".join(r_parts)})
        blocks.append({"type": "text", "text": "".join(c_parts)})
        return JSONResponse({
            "id": msg_id, "type": "message", "role": "assistant", "model": MODEL_NAME,
            "content": blocks, "stop_reason": reason,
            "usage": {"input_tokens": pt, "output_tokens": gt, "cache_read_input_tokens": ct},
        })

    async def anth_sse():
        yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'model': MODEL_NAME, 'content': [], 'usage': {'input_tokens': len(prompt_ids), 'output_tokens': 0}}})}\n\n"
        cur_kind = None
        blk_idx = -1
        pt = ct = gt = 0
        reason = "max_tokens"
        async for ev, kind, delta, pt, ct, gt in _iter_decoded(out_q, stop, gen_req):
            if ev == "delta":
                btype = "thinking" if kind == "reasoning" else "text"
                if btype != cur_kind:
                    if blk_idx >= 0:
                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                    blk_idx += 1
                    cur_kind = btype
                    blk = {"type": btype, btype: ""}
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': blk_idx, 'content_block': blk})}\n\n"
                d = {"type": "thinking_delta", "thinking": delta} if btype == "thinking" else {"type": "text_delta", "text": delta}
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': blk_idx, 'delta': d}, ensure_ascii=False)}\n\n"
            elif ev == "done":
                reason = "end_turn" if kind == "stop" else "max_tokens"
                if blk_idx >= 0:
                    yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': blk_idx})}\n\n"
                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': reason}, 'usage': {'output_tokens': gt}})}\n\n"
                yield "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"
                break
    return StreamingResponse(anth_sse(), media_type="text/event-stream")


def main():
    global WORKER, TOKENIZER, MODEL_NAME, NATIVE, HANDLE
    ap = argparse.ArgumentParser(description="glm53-8bit-metal Dual-Mac TP=2 bare-metal server")
    ap.add_argument("--model", required=True, help="Path to GLM-5.3-4bit-MTP or GLM-5.3-4bit")
    ap.add_argument("--mtp-dir", default="")
    ap.add_argument("--model-name", default="GLM-5.3-8bit")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8125)
    ap.add_argument("--max-ctx", type=int, default=524288)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--peer-ip", default="192.168.0.1")
    ap.add_argument("--rdma-port", type=int, default=52565)
    ap.add_argument("--dev0", default="rdma_en13")
    ap.add_argument("--dev1", default="rdma_en4")
    ap.add_argument("--dev2", default="rdma_en3")
    ap.add_argument("--dev3", default="rdma_en2")
    args = ap.parse_args()

    MODEL_NAME = args.model_name
    root = Path(__file__).resolve().parent
    dylib = str(root / "build" / "libglm53_8bit_metal.dylib")
    metallib = str(root / "build" / "glm53_8bit.metallib")
    metal_src = str(root / "metal" / "kernels_glm53_8bit.metal")
    if not os.path.exists(metallib) or (os.path.exists(metal_src) and os.path.getmtime(metal_src) > os.path.getmtime(metallib)):
        metallib = metal_src

    t0 = time.perf_counter()
    model_path = Path(args.model)
    TOKENIZER = PreTrainedTokenizerFast(
        tokenizer_file=str(model_path / "tokenizer.json"),
        chat_template=(model_path / "chat_template.jinja").read_text(),
    )
    NATIVE = Glm53Native(dylib)
    HANDLE = NATIVE.lib.glm53_create(str(model_path).encode(), metallib.encode(), args.mtp_dir.encode(), args.max_ctx, args.slots, 0, 2, args.peer_ip.encode(), args.rdma_port, args.dev0.encode(), args.dev1.encode(), args.dev2.encode(), args.dev3.encode())
    if not HANDLE:
        sys.exit("FATAL: glm53_create failed")

    # Warmup Metal 4.1 pipelines (prefill + 2 decode steps) so 1st HTTP request has 0 JIT spike!
    try:
        w_ids = (ctypes.c_int32 * 4)(154822, 154824, 154827, 154828)
        w_c = ctypes.c_uint32(0)
        w_out = (ctypes.c_int32 * 8)()
        NATIVE.lib.glm53_prefill(HANDLE, 0, w_ids, 4, ctypes.c_float(0.0), ctypes.c_float(1.0), ctypes.c_int32(0), ctypes.c_uint64(42), ctypes.byref(w_c))
        NATIVE.lib.glm53_decode_step(HANDLE, 0, w_out, 8, -1)
        NATIVE.lib.glm53_decode_step(HANDLE, 0, w_out, 8, 0)
        NATIVE.lib.glm53_reset_stats(HANDLE)
    except Exception as _we:
        print(f"[server] Warmup note: {_we}", flush=True)

    WORKER = EngineWorker(NATIVE, HANDLE, max_slots=args.slots)
    print(f"[server] Ready on http://{args.host}:{args.port} in {time.perf_counter() - t0:.2f}s "
          f"(slots={args.slots}, max_ctx={args.max_ctx}, mtp={NATIVE.lib.glm53_has_mtp(HANDLE)})", flush=True)

    def _cleanup(*_):
        if WORKER:
            WORKER.shutdown()
        if NATIVE and HANDLE:
            NATIVE.lib.glm53_destroy(HANDLE)
        os._exit(0)

    signal.signal(signal.SIGTERM, _cleanup)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
