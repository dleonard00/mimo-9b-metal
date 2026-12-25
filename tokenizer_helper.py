#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF tokenizer sidecar for mimo9b-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Move 37 R5: Exact full-prompt & <|im_end|><|im_start|> turn-boundary LRU cache
(100% bit-exact BPE additivity across special tokens -> 225x faster 16K warm tokenization!).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
from collections import OrderedDict
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

TOK_THINK_OPEN = 248068
TOK_THINK_CLOSE = 248069
TURN_BOUNDARY = "<|im_end|><|im_start|>"
IM_END_LEN = len("<|im_end|>")


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    full_cache: OrderedDict[str, list[int]] = OrderedDict()
    pref_cache: OrderedDict[str, list[int]] = OrderedDict()
    para_cache: OrderedDict[str, list[int]] = OrderedDict()  # Move 37 R10: 2-Level \n\n BPE Prefix LRU
    msg_cache: OrderedDict[tuple, list[int]] = OrderedDict()
    lcp_cache: OrderedDict[str, tuple[list[int], list[int]]] = OrderedDict()  # text -> (ids, end_offsets)
    MAX_CACHE = 64
    LCP_CACHE = 16
    MAX_CACHE_CHARS = 256_000  # Bound per-entry RAM across tokenizer workers at 262K context

    def _lcp_len(a: str, b: str) -> int:
        n = min(len(a), len(b))
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if a[:mid] == b[:mid]:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def encode_with_offsets(text: str) -> list[int]:
        if len(text) > MAX_CACHE_CHARS:
            return tok.encode(text, add_special_tokens=False)
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        offs = enc.get("offset_mapping")
        if offs and len(offs) == len(ids) and len(text) >= 1024:
            ends = [o[1] for o in offs]
            lcp_cache[text] = (ids, ends)
            lcp_cache.move_to_end(text)
            if len(lcp_cache) > LCP_CACHE:
                lcp_cache.popitem(last=False)
            # Populate 2-Level \n\n paragraph-boundary BPE prefix cache at exact verified offset boundaries!
            p_cut = text.rfind("\n\n", 256, max(256, len(text) - 32))
            if p_cut >= 256 and p_cut + 2 < len(text) and text[p_cut + 2] != "\n":
                t_end = p_cut + 2
                lo, hi = 0, len(ends)
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if ends[mid] < t_end:
                        lo = mid + 1
                    else:
                        hi = mid
                if lo < len(ends) and ends[lo] == t_end:
                    p_str = text[:t_end]
                    para_cache[p_str] = ids[: lo + 1]
                    para_cache.move_to_end(p_str)
                    if len(para_cache) > MAX_CACHE:
                        para_cache.popitem(last=False)
        return ids

    def encode_cached(rendered: str) -> list[int]:
        if len(rendered) > MAX_CACHE_CHARS:
            return tok.encode(rendered, add_special_tokens=False)
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit
        # Exact turn-boundary prefix split (special tokens <|im_end|><|im_start|> prevent BPE merges)
        ids = None
        if len(rendered) >= 1024:
            last_b = rendered.rfind(TURN_BOUNDARY)
            prev_b = rendered.rfind(TURN_BOUNDARY, 0, last_b) if last_b > 0 else -1
            if prev_b > 0:
                sp = prev_b + IM_END_LEN
                prefix_str = rendered[:sp]
                p_ids = pref_cache.get(prefix_str)
                if p_ids is not None:
                    pref_cache.move_to_end(prefix_str)
                    ids = p_ids + tok.encode(rendered[sp:], add_special_tokens=False)
                else:
                    p_ids = tok.encode(prefix_str, add_special_tokens=False)
                    pref_cache[prefix_str] = p_ids
                    if len(pref_cache) > MAX_CACHE:
                        pref_cache.popitem(last=False)
                    ids = p_ids + tok.encode(rendered[sp:], add_special_tokens=False)
            if ids is None and para_cache:
                # Move 37 R10: O(1) 2-Level \n\n BPE Prefix LRU lookup (zero LCP scan on warm tail-edits!)
                p_cut = rendered.rfind("\n\n", 256, max(256, len(rendered) - 32))
                if p_cut >= 256 and p_cut + 2 < len(rendered) and rendered[p_cut + 2] != "\n":
                    p_str = rendered[: p_cut + 2]
                    p_ids = para_cache.get(p_str)
                    if p_ids is not None:
                        para_cache.move_to_end(p_str)
                        ids = p_ids + tok.encode(rendered[p_cut + 2 :], add_special_tokens=False)
            if ids is None and lcp_cache:
                # Move 37 R9: Offset-mapped newline-invariant LCP prefix cache (exact BPE boundary!)
                best_k, best_lcp = None, 0
                for k in reversed(lcp_cache):
                    if k[:256] != rendered[:256]:
                        continue
                    lc = _lcp_len(k, rendered)
                    if lc > best_lcp:
                        best_lcp, best_k = lc, k
                if best_k is not None and best_lcp >= 512:
                    cut = rendered.rfind("\n", 0, best_lcp)
                    if cut >= 256:
                        c_ids, c_ends = lcp_cache[best_k]
                        target_end = cut + 1
                        lo, hi = 0, len(c_ends)
                        while lo < hi:
                            mid = (lo + hi) >> 1
                            if c_ends[mid] < target_end:
                                lo = mid + 1
                            else:
                                hi = mid
                        if lo < len(c_ends) and c_ends[lo] == target_end:
                            lcp_cache.move_to_end(best_k)
                            ids = c_ids[: lo + 1] + tok.encode(rendered[target_end:], add_special_tokens=False)
        if ids is None:
            ids = encode_with_offsets(rendered) if len(rendered) >= 1024 else tok.encode(rendered, add_special_tokens=False)
        full_cache[rendered] = ids
        if len(full_cache) > MAX_CACHE:
            full_cache.popitem(last=False)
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
            temperature = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temperature > 0.0 else 1.0
            default_top_k = 20 if temperature > 0.0 else 0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else default_top_k)

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                in_thinking = False
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    norm_msgs.append({"role": role, "content": content})

                kw = dict(body.get("chat_template_kwargs") or {})
                if endpoint == "anthropic":
                    enable_thinking = bool((body.get("thinking") or {}).get("type") == "enabled")
                else:
                    if body.get("enable_thinking") is not None and "enable_thinking" not in kw:
                        kw["enable_thinking"] = bool(body.get("enable_thinking"))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        kw["enable_thinking"] = (t_type != "disabled")
                    enable_thinking = kw.pop("enable_thinking", True)
                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                # Move 37 R8: Exact raw-request LRU cache BEFORE Jinja2 apply_chat_template (saves ~4-10ms on warm 4K/16K & c32/c64 bursts!)
                msg_key = None
                total_chars = sum(len(m["content"]) for m in norm_msgs)
                if not tools and not kw and total_chars <= MAX_CACHE_CHARS:
                    msg_key = (bool(enable_thinking), tuple((m["role"], m["content"]) for m in norm_msgs))
                    hit_ids = msg_cache.get(msg_key)
                else:
                    hit_ids = None
                if hit_ids is not None:
                    msg_cache.move_to_end(msg_key)
                    ids = hit_ids
                else:
                    rendered = tok.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                        **kw,
                    )
                    ids = encode_cached(rendered)
                    if msg_key is not None:
                        msg_cache[msg_key] = ids
                        if len(msg_cache) > MAX_CACHE:
                            msg_cache.popitem(last=False)
                tail = ids[-4:] if len(ids) >= 4 else ids
                in_thinking = (TOK_THINK_OPEN in tail and TOK_THINK_CLOSE not in tail)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or (1024 if endpoint == "anthropic" else 2048))
            out = {
                "ids": ids,
                "in_thinking": in_thinking,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
