#!/usr/bin/env python3
"""Unified OpenAI-API benchmark for Muse Glimmer 1.5 (works identically on vLLM and llama.cpp)."""
import argparse
import concurrent.futures
import json
import statistics
import time
import urllib.request


def stream_chat(base_url: str, model: str, messages: list, max_tokens: int,
                temperature: float = 1.0, top_p: float = 0.95, top_k: int = 64,
                reasoning_effort: str | None = "low", timeout: int = 600) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_tok_t = None
    last_tok_t = None
    chunks = 0
    content_parts = []
    reasoning_parts = []
    usage = {}
    timings = {}
    metrics = {}

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            if obj.get("metrics"):
                metrics = obj["metrics"]
            for ch in obj.get("choices", []):
                delta = ch.get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if c or r:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    last_tok_t = now
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)

    t_end = time.perf_counter()
    ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
    gen_s = (last_tok_t - first_tok_t) if (first_tok_t and last_tok_t and last_tok_t > first_tok_t) else max(t_end - t0 - ttft, 1e-6)
    prompt_toks = usage.get("prompt_tokens") or timings.get("prompt_n") or 0
    comp_toks = usage.get("completion_tokens") or timings.get("predicted_n") or chunks

    # Pure decode speed (client-side SSE, plus server-side if reported)
    decode_tps = (comp_toks - 1) / gen_s if comp_toks > 1 else comp_toks / max(gen_s, 1e-6)
    srv_decode_tps = None
    if timings.get("predicted_per_second"):
        srv_decode_tps = float(timings["predicted_per_second"])
    elif metrics.get("mean_itl_ms") and float(metrics["mean_itl_ms"]) > 0:
        srv_decode_tps = 1000.0 / float(metrics["mean_itl_ms"])

    prefill_tps = (prompt_toks / ttft) if (prompt_toks > 0 and ttft > 0) else 0.0
    if timings.get("prompt_per_second"):
        srv_prefill_tps = float(timings["prompt_per_second"])
    else:
        srv_prefill_tps = prefill_tps

    return {
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t_end - t0, 4),
        "decode_tps": round(decode_tps, 2),
        "srv_decode_tps": round(srv_decode_tps, 2) if srv_decode_tps else None,
        "prefill_tps": round(prefill_tps, 1),
        "srv_prefill_tps": round(srv_prefill_tps, 1),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        "spec_metrics": metrics.get("speculative_decoding"),
        "content_len": len("".join(content_parts)),
        "reasoning_len": len("".join(reasoning_parts)),
    }


def make_unique_prompt(target_tokens: int, salt: int) -> str:
    # ~13 tokens per line, non-repeating so prefix cache & compression don't cheat
    lines = [f"Telemetry log batch {salt} — summarize the final checksum after reading every record:"]
    n_lines = max(10, target_tokens // 13)
    for i in range(n_lines):
        v1 = (i * 7919 + salt * 104729) % 999983
        v2 = (i * 3571 + salt * 65521) % 99991
        lines.append(f"rec-{salt}-{i:06d}: sensor={v1} delta={v2} status={'OK' if (i+salt)%7 else 'WARN'}")
    lines.append("Reply with ONLY the word DONE.")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8032")
    ap.add_argument("--model", default="muse-glimmer-1.5-30b-nvfp4")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--prefill-lens", default="4096,16384,32768,65536,131072")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--skip-prefill", action="store_true")
    ap.add_argument("--skip-concurrency", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    results = {"url": args.url, "model": args.model, "workloads": {}, "prefill": [], "concurrency": None}

    # Warmup
    _ = stream_chat(args.url, args.model, [{"role": "user", "content": "Say hi in 3 words."}], max_tokens=128, reasoning_effort="low")

    workloads = [
        ("prose_t1", "Write a clear, vivid 500-word essay explaining how deep-sea hydrothermal vents sustain ecosystems without sunlight.", 1024, 1.0, "low"),
        ("reasoning_t1", "Find the last two digits of 7^2026 + 3^2026. Show every modular arithmetic step clearly and verify your answer.", 2048, 1.0, "high"),
        ("code_t1", "Write a complete, well-commented Python implementation of an LRU cache with TTL expiration and thread safety, plus a brief complexity analysis.", 1536, 1.0, "low"),
        ("code_t0", "Write a complete, well-commented Python implementation of a Red-Black Tree supporting insert, search, and in-order traversal.", 1536, 0.0, "low"),
    ]

    for name, prompt, max_tok, temp, effort in workloads:
        runs = []
        for r in range(args.runs):
            res = stream_chat(
                args.url, args.model,
                [{"role": "user", "content": f"{prompt}\n(Run #{r+1})"}],
                max_tokens=max_tok, temperature=temp,
                top_p=0.95 if temp > 0 else 1.0, top_k=64 if temp > 0 else -1,
                reasoning_effort=effort,
            )
            runs.append(res)
            print(f"[{name} r{r+1}] comp={res['completion_tokens']} decode={res['decode_tps']} tok/s (srv={res['srv_decode_tps']}) ttft={res['ttft_s']}s spec={res['spec_metrics']}", flush=True)
        med = statistics.median([x["srv_decode_tps"] or x["decode_tps"] for x in runs])
        med_cli = statistics.median([x["decode_tps"] for x in runs])
        results["workloads"][name] = {"median_tps": round(med, 2), "median_cli_tps": round(med_cli, 2), "runs": runs}

    if not args.skip_prefill and args.prefill_lens:
        salt_base = int(time.time()) % 100000
        for idx, tok_len in enumerate(int(x) for x in args.prefill_lens.split(",") if x.strip()):
            try:
                p = make_unique_prompt(tok_len, salt_base + idx * 17)
                res = stream_chat(args.url, args.model, [{"role": "user", "content": p}], max_tokens=64, temperature=0.0, top_p=1.0, top_k=-1, reasoning_effort="low")
                results["prefill"].append({"target_tokens": tok_len, **res})
                print(f"[prefill {tok_len}] actual={res['prompt_tokens']} cached={res['cached_tokens']} ttft={res['ttft_s']}s prefill={res['prefill_tps']} tok/s", flush=True)
            except Exception as e:
                print(f"[prefill {tok_len}] FAILED: {e}", flush=True)
                results["prefill"].append({"target_tokens": tok_len, "error": str(e)})
                break

    if not args.skip_concurrency and args.concurrency > 1:
        prompts = [
            f"Write a self-contained Python module implementing algorithm #{i}: "
            + ["Dijkstra shortest path", "A* grid pathfinding", "B-tree insertion", "Consistent hashing ring"][i % 4]
            + " with docstrings and example usage."
            for i in range(args.concurrency)
        ]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [
                ex.submit(stream_chat, args.url, args.model, [{"role": "user", "content": p}], 1024, 1.0, 0.95, 64, "low")
                for p in prompts
            ]
            c_runs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_toks = sum(r["completion_tokens"] for r in c_runs)
        agg_tps = tot_toks / max(wall, 1e-6)
        per_stream = statistics.mean([r["decode_tps"] for r in c_runs])
        results["concurrency"] = {
            "streams": args.concurrency,
            "wall_s": round(wall, 3),
            "total_completion_tokens": tot_toks,
            "aggregate_tps": round(agg_tps, 2),
            "mean_per_stream_tps": round(per_stream, 2),
            "runs": c_runs,
        }
        print(f"[concurrency C={args.concurrency}] agg={agg_tps:.1f} tok/s per_stream={per_stream:.1f} tok/s wall={wall:.2f}s", flush=True)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
