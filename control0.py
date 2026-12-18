#!/usr/bin/env python3
"""Control 0 benchmark for ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit using latest mlx + mlx-vlm."""
import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.generate import generate_step
from transformers import AutoTokenizer

DEFAULT_MODEL_DIR = (
    os.environ.get("MODEL_DIR")
    or os.environ.get("MIMO9B_MODEL_DIR")
    or os.path.expanduser("~/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit")
)

PROMPTS = [
    ("code_fib", "Write a concise Python function using fast doubling to compute the nth Fibonacci number, with type hints and edge-case handling."),
    ("math_dp", "Compute the number of ways to climb 12 stairs taking 1, 2, or 3 steps at a time. Show the recurrence and final integer."),
    ("prose_sys", "Explain how modern operating system kernels manage virtual memory, page tables, TLBs, and copy-on-write in 3 short sections."),
    ("logic_grid", "Three developers (Alice, Bob, Carol) use Rust, Go, and Zig on Linux, macOS, and BSD. Alice does not use Linux or Rust. The Go user is on macOS. Bob uses BSD. Who uses which language and OS?"),
    ("json_api", "Generate a valid OpenAPI 3.0 JSON snippet for a POST /jobs endpoint accepting a task name, priority (1-5), and payload object."),
    ("sql_opt", "Describe a practical step-by-step workflow to diagnose and optimize a slow analytical SQL query on a 500M-row PostgreSQL table."),
]

def build_needle(n_chunks=125, code="ZIRCON-8842-NOVA"):
    filler = (
        "The telemetry subsystem aggregates sensor streams across distributed clusters "
        "using ring buffers, monotonic timestamps, and deterministic checksums. "
    )
    parts = [filler] * n_chunks
    parts.insert(n_chunks // 2, f"\nCRITICAL ARCHIVE RECORD: The secret authorization code is {code}.\n")
    return "".join(parts) + "\nWhat is the secret authorization code? Reply with ONLY the code."

def main():
    ap = argparse.ArgumentParser(description="Control 0 MLX baseline benchmark for MiMo-V2.6-Distill-Qwen-9B-4bit.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", default="control0.json")
    args = ap.parse_args()
    model_dir = args.model_dir

    t0 = time.perf_counter()
    model, processor = load(model_dir, trust_remote_code=True)
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    load_s = time.perf_counter() - t0
    print(f"Loaded MLX Control 0 in {load_s:.2f}s (mlx {mx.__version__})", flush=True)

    # Debug prompt top-5 logits for exact parity verification
    dbg_str = tok.apply_chat_template(
        [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    dbg_ids = tok.encode(dbg_str, add_special_tokens=False)
    x = mx.array([dbg_ids], dtype=mx.int32)
    out = model.language_model(x)
    logits = out.logits[0, -1, :].astype(mx.float32)
    mx.eval(logits)
    top_idx = mx.argsort(logits)[-5:][::-1].tolist()
    top5 = [(int(i), round(float(logits[i].item()), 4)) for i in top_idx]
    print(f"Debug prompt len={len(dbg_ids)} top5={top5}", flush=True)

    stop_ids = {248044, 248046}

    def run_one(prompt_text: str, max_tokens: int = 256):
        p_str = tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = tok.encode(p_str, add_special_tokens=False)
        inp = mx.array([ids], dtype=mx.int32)
        gen = []
        t_s = time.perf_counter()
        ttft = None
        for token, _ in generate_step(inp, model, None, None, max_tokens=max_tokens, temperature=0.0):
            tid = int(token)
            if ttft is None:
                ttft = time.perf_counter() - t_s
            if tid in stop_ids:
                break
            gen.append(tid)
            if len(gen) >= max_tokens:
                break
        wall = time.perf_counter() - t_s
        if ttft is None:
            ttft = wall
        dec_s = max(wall - ttft, 1e-6)
        dec_tps = max(len(gen) - 1, 0) / dec_s if len(gen) > 1 else len(gen) / wall
        return {
            "prompt_tokens": len(ids),
            "completion_tokens": len(gen),
            "ttft_s": round(ttft, 4),
            "wall_s": round(wall, 4),
            "dec_toks_s": round(dec_tps, 2),
            "token_ids": gen,
            "text": tok.decode(gen, skip_special_tokens=True),
        }

    # Warmup
    run_one("What is 17 * 23? Reply with just the number.", max_tokens=16)

    c1_t0 = {}
    for name, prompt in PROMPTS:
        r = run_one(prompt, max_tokens=256)
        c1_t0[name] = r
        print(f"  {name:10s}: dec={r['dec_toks_s']:6.2f} tok/s  ttft={r['ttft_s']*1e3:5.1f}ms  toks={r['completion_tokens']}", flush=True)
    med = statistics.median([r["dec_toks_s"] for r in c1_t0.values()])
    mx_tps = max(r["dec_toks_s"] for r in c1_t0.values())
    print(f"MEDIAN c1 T=0.0: {med:.2f} tok/s (max {mx_tps:.2f})", flush=True)

    # 4K cold prefill + Needle
    needle_prompt = build_needle(n_chunks=170, code="ZIRCON-8842-NOVA")
    rn = run_one(needle_prompt, max_tokens=32)
    pf_tps = rn["prompt_tokens"] / rn["ttft_s"]
    n_ok = "ZIRCON-8842-NOVA" in rn["text"]
    print(f"4K cold prefill: {pf_tps:.1f} tok/s (ttft={rn['ttft_s']:.3f}s, ptoks={rn['prompt_tokens']}) needle={n_ok} got={rn['text'].strip()!r}", flush=True)

    brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_gib = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024**3)
    res = {
        "hardware": f"{brand} ({mem_gib} GiB)",
        "engine": f"mlx {mx.__version__} + mlx-vlm",
        "model": "ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit",
        "load_s": round(load_s, 3),
        "debug_prompt_ids": dbg_ids,
        "debug_top5": top5,
        "c1_t0_med": round(med, 2),
        "c1_t0_max": round(mx_tps, 2),
        "c1_t0": c1_t0,
        "pf_4k_cold_toks_s": round(pf_tps, 1),
        "pf_4k_cold_ttft_s": rn["ttft_s"],
        "pf_4k_ptoks": rn["prompt_tokens"],
        "needle_4k": n_ok,
        "needle_4k_text": rn["text"].strip(),
    }
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"Saved {args.out} OK", flush=True)

if __name__ == "__main__":
    main()
