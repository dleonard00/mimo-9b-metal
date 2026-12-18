#!/usr/bin/env python3
"""Direct dylib benchmark for mimo-9b-metal (c1 T=0.0 6 prompts + exact parity + 4K needle + c4)."""
import argparse
import ctypes
import json
import os
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer

DEFAULT_MODEL_DIR = (
    os.environ.get("MODEL_DIR")
    or os.environ.get("MIMO9B_MODEL_DIR")
    or os.path.expanduser("~/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit")
)
DEFAULT_DRAFT_DIR = os.environ.get("DRAFT_DIR") or os.environ.get("MIMO9B_DFLASH_DIR") or ""
STOP_IDS = {248044, 248046}

PROMPTS = [
    ("code_fib", "Write a concise Python function using fast doubling to compute the nth Fibonacci number, with type hints and edge-case handling."),
    ("math_dp", "Compute the number of ways to climb 12 stairs taking 1, 2, or 3 steps at a time. Show the recurrence and final integer."),
    ("prose_sys", "Explain how modern operating system kernels manage virtual memory, page tables, TLBs, and copy-on-write in 3 short sections."),
    ("logic_grid", "Three developers (Alice, Bob, Carol) use Rust, Go, and Zig on Linux, macOS, and BSD. Alice does not use Linux or Rust. The Go user is on macOS. Bob uses BSD. Who uses which language and OS?"),
    ("json_api", "Generate a valid OpenAPI 3.0 JSON snippet for a POST /jobs endpoint accepting a task name, priority (1-5), and payload object."),
    ("sql_opt", "Describe a practical step-by-step workflow to diagnose and optimize a slow analytical SQL query on a 500M-row PostgreSQL table."),
]

def build_needle(n_chunks=170, code="ZIRCON-8842-NOVA"):
    filler = (
        "The telemetry subsystem aggregates sensor streams across distributed clusters "
        "using ring buffers, monotonic timestamps, and deterministic checksums. "
    )
    parts = [filler] * n_chunks
    parts.insert(n_chunks // 2, f"\nCRITICAL ARCHIVE RECORD: The secret authorization code is {code}.\n")
    return "".join(parts) + "\nWhat is the secret authorization code? Reply with ONLY the code."

def main():
    ap = argparse.ArgumentParser(description="Direct dylib benchmark for mimo-9b-metal.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--draft-dir", "--dflash-dir", dest="draft_dir", default=DEFAULT_DRAFT_DIR)
    ap.add_argument("--control0", default="control0.json")
    args = ap.parse_args()
    model_dir = args.model_dir
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    ctrl0 = json.loads(Path(args.control0).read_text()) if Path(args.control0).exists() else {}
    ctrl0_c1 = ctrl0.get("c1_t0", {})

    lib = ctypes.CDLL("./build/libmimo9b_metal.dylib")
    lib.mimo9b_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.mimo9b_create.restype = ctypes.c_void_p
    lib.mimo9b_destroy.argtypes = [ctypes.c_void_p]
    lib.mimo9b_slot_prefill.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.mimo9b_slot_prefill.restype = ctypes.c_int32
    lib.mimo9b_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.mimo9b_step_c1.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.mimo9b_step_c1.restype = ctypes.c_int32
    lib.mimo9b_step_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.mimo9b_step_batch.restype = ctypes.c_int32
    lib.mimo9b_get_spec_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]

    df_dir = args.draft_dir
    h = lib.mimo9b_create(model_dir.encode(), b"metal/kernels_mimo9b.metal", df_dir.encode(), ctypes.c_uint32(32768))
    assert h, "mimo9b_create failed"

    def encode_p(txt):
        s = tok.apply_chat_template([{"role": "user", "content": txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return tok.encode(s, add_special_tokens=False)

    def run_c1(ids, max_tokens=256):
        arr = (ctypes.c_int32 * len(ids))(*ids)
        cached = ctypes.c_uint32(0)
        pf_ms = ctypes.c_double(0.0)
        ft = ctypes.c_int32(0)
        t0 = time.perf_counter()
        rc = lib.mimo9b_slot_prefill(h, 0, arr, len(ids), 0.0, 0, 1.0, 42, ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(ft))
        assert rc == 0
        ttft = time.perf_counter() - t0
        gen = []
        if ft.value not in STOP_IDS:
            gen.append(ft.value)
        out = (ctypes.c_int32 * 16)()
        cnt = ctypes.c_int32(0)
        while len(gen) < max_tokens and (not gen or gen[-1] not in STOP_IDS):
            rc = lib.mimo9b_step_c1(h, 0, max_tokens - len(gen), out, ctypes.byref(cnt))
            assert rc == 0
            done = False
            for i in range(cnt.value):
                tid = out[i]
                if tid in STOP_IDS:
                    done = True
                    break
                gen.append(tid)
                if len(gen) >= max_tokens:
                    done = True
                    break
            if done:
                break
        wall = time.perf_counter() - t0
        lib.mimo9b_slot_release(h, 0)
        dec_s = max(wall - ttft, 1e-6)
        dec_tps = max(len(gen) - 1, 0) / dec_s if len(gen) > 1 else len(gen) / wall
        return gen, dec_tps, ttft

    # Warmup
    run_c1(encode_p("What is 17 * 23? Reply with just the number."), max_tokens=16)

    c0, p0, a0, e0 = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    lib.mimo9b_get_spec_stats(h, ctypes.byref(c0), ctypes.byref(p0), ctypes.byref(a0), ctypes.byref(e0))

    speeds = []
    exact = 0
    pref64 = 0
    for name, prompt in PROMPTS:
        ids = encode_p(prompt)
        gen, tps, ttft = run_c1(ids, max_tokens=256)
        speeds.append(tps)
        ref = (ctrl0_c1.get(name) or {}).get("token_ids", [])
        m = 0
        for a, b in zip(gen, ref):
            if a == b:
                m += 1
            else:
                break
        if ref and gen == ref:
            exact += 1
        if m >= min(64, len(ref)) and len(ref) > 0:
            pref64 += 1
        print(f"  {name:10s}: dec={tps:6.2f} tok/s  ttft={ttft*1e3:5.1f}ms  toks={len(gen):3d}  match={m}/{len(ref)}", flush=True)

    c1, p1, a1, e1 = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    lib.mimo9b_get_spec_stats(h, ctypes.byref(c1), ctypes.byref(p1), ctypes.byref(a1), ctypes.byref(e1))
    dc, dp, da, de = c1.value - c0.value, p1.value - p0.value, a1.value - a0.value, e1.value - e0.value
    me = de / dc if dc else 1.0
    ar = 100.0 * da / dp if dp else 0.0
    print(f"MEDIAN c1 T=0.0: {statistics.median(speeds):.2f} tok/s (max {max(speeds):.2f}) | exact={exact}/6 pref64={pref64}/6 | mean_emit={me:.2f} acc={ar:.1f}%", flush=True)

    # 4K cold prefill + Needle
    n_ids = encode_p(build_needle(170, "ZIRCON-8842-NOVA"))
    ngen, _, nttft = run_c1(n_ids, max_tokens=32)
    ntxt = tok.decode(ngen, skip_special_tokens=True).strip()
    print(f"4K cold prefill: {len(n_ids)/nttft:.1f} tok/s (ttft={nttft:.3f}s, ptoks={len(n_ids)}) needle={'ZIRCON-8842-NOVA' in ntxt} got={ntxt!r}", flush=True)

    # c4 concurrent (4 slots x 128 tokens)
    c4_prompts = [encode_p(p) for _, p in PROMPTS[:4]]
    t_c4 = time.perf_counter()
    gens = [[] for _ in range(4)]
    active = []
    for s, pids in enumerate(c4_prompts):
        arr = (ctypes.c_int32 * len(pids))(*pids)
        cached, pf_ms, ft = ctypes.c_uint32(0), ctypes.c_double(0.0), ctypes.c_int32(0)
        lib.mimo9b_slot_prefill(h, s, arr, len(pids), 0.0, 0, 1.0, 42, ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(ft))
        if ft.value not in STOP_IDS:
            gens[s].append(ft.value)
        active.append(s)
    t_dec0 = time.perf_counter()
    dec_toks = 0
    s_arr = (ctypes.c_int32 * 4)()
    out_b = (ctypes.c_int32 * 64)()
    cnt_b = (ctypes.c_int32 * 4)()
    while active:
        B = len(active)
        for i, s in enumerate(active):
            s_arr[i] = s
        if B == 1:
            cnt1 = ctypes.c_int32(0)
            lib.mimo9b_step_c1(h, active[0], 128 - len(gens[active[0]]), out_b, ctypes.byref(cnt1))
            cnt_b[0] = cnt1.value
        else:
            lib.mimo9b_step_batch(h, s_arr, B, out_b, cnt_b)
        still = []
        for i, s in enumerate(active):
            done = False
            for k in range(cnt_b[i]):
                tid = out_b[i * 16 + k]
                if tid in STOP_IDS:
                    done = True
                    break
                gens[s].append(tid)
                dec_toks += 1
                if len(gens[s]) >= 128:
                    done = True
                    break
            if done:
                lib.mimo9b_slot_release(h, s)
            else:
                still.append(s)
        active = still
    wall_c4 = time.perf_counter() - t_c4
    dec_c4 = time.perf_counter() - t_dec0
    tot_c4 = sum(len(g) for g in gens)
    print(f"c4 concurrent: agg_dec={dec_toks/dec_c4:.2f} tok/s, agg_e2e={tot_c4/wall_c4:.2f} tok/s ({tot_c4} toks)", flush=True)

    lib.mimo9b_destroy(h)

if __name__ == "__main__":
    main()
