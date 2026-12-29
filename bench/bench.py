#!/usr/bin/env python3
"""Benchmark an OpenAI-compatible TensorFold / gateway endpoint.

Measures client-observed TTFT, decode throughput, aggregate throughput, and
TensorFold speculative-decoding stats when the server returns them.
"""
import argparse, concurrent.futures, http.client, json, statistics, sys, time
from pathlib import Path
from urllib.parse import urlsplit

PROMPTS = {
    "prose": "Explain how speculative decoding speeds up LLM inference. Give a clear, structured answer with examples.",
    "code": "Write a Python function that parses an SSE stream from an OpenAI-compatible endpoint, tracks TTFT and tokens per second, and handles [DONE]. Include a short usage example.",
    "chat": "Plan a three-day weekend trip to a city with good food, walking, and one day trip. Keep it practical.",
}

def one_request(host, port, model, token, prompt, max_tokens, temperature, top_k, timeout, no_thinking=False):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": top_k,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if no_thinking:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", body=json.dumps(body), headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read(2000).decode("utf-8", "replace")
            return {"error": f"HTTP {resp.status}: {err}", "ok": False}
        first = None
        last = None
        usage = None
        tf = None
        spec = None
        chunks = 0
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                obj = json.loads(payload)
            except Exception:
                continue
            chunks += 1
            now = time.perf_counter()
            if first is None and obj.get("choices"):
                delta = obj["choices"][0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    first = now
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("tensorfold"):
                tf = obj["tensorfold"]
            if obj.get("speculative"):
                spec = obj["speculative"]
            if obj.get("choices") and obj["choices"][0].get("finish_reason"):
                last = now
        end = time.perf_counter()
        if first is None:
            first = end
        if last is None:
            last = end
        completion = (usage or {}).get("completion_tokens", 0)
        prompt_tokens = (usage or {}).get("prompt_tokens", 0)
        decode_s = max(last - first, 1e-6)
        client_tps = completion / decode_s if completion else 0.0
        return {
            "ok": True,
            "ttft_s": first - t0,
            "total_s": end - t0,
            "decode_s": decode_s,
            "completion_tokens": completion,
            "prompt_tokens": prompt_tokens,
            "client_tps": client_tps,
            "engine_tps": (tf or {}).get("tokens_per_second"),
            "engine_prefill_s": (tf or {}).get("prefill_seconds"),
            "engine_ttft_s": (tf or {}).get("time_to_first_token"),
            "acceptance_rate": (spec or {}).get("acceptance_rate"),
            "drafted": (spec or {}).get("drafted"),
            "accepted": (spec or {}).get("accepted"),
            "rounds": (spec or {}).get("rounds"),
            "chunks": chunks,
        }
    except Exception as e:
        return {"error": repr(e), "ok": False}
    finally:
        conn.close()

def summarize(results, wall_s):
    ok = [r for r in results if r.get("ok")]
    if not ok:
        return {"ok": 0, "errors": [r.get("error") for r in results][:3]}
    comp = sum(r["completion_tokens"] for r in ok)
    def med(key):
        vals = [r[key] for r in ok if r.get(key) is not None]
        return round(statistics.median(vals), 3) if vals else None
    acc = [r["acceptance_rate"] for r in ok if r.get("acceptance_rate") is not None]
    return {
        "ok": len(ok),
        "errors": len(results) - len(ok),
        "wall_s": round(wall_s, 3),
        "aggregate_tps": round(comp / wall_s, 2) if wall_s > 0 else None,
        "median_client_tps": med("client_tps"),
        "median_engine_tps": med("engine_tps"),
        "median_ttft_s": med("ttft_s"),
        "median_total_s": med("total_s"),
        "median_acceptance": round(statistics.median(acc), 3) if acc else None,
        "total_completion_tokens": comp,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--model", default="Qwen4-35B-FP8")
    ap.add_argument("--token-file", default="")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="prose")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    u = urlsplit(args.url)
    host = u.hostname or "127.0.0.1"
    port = u.port or (443 if u.scheme == "https" else 80)
    token = Path(args.token_file).read_text().strip() if args.token_file else ""
    prompt = PROMPTS[args.prompt]

    # Warmup
    for _ in range(args.warmup):
        one_request(host, port, args.model, token, "Say hello.", 32, 0.0, 20, args.timeout, args.no_thinking)

    t0 = time.perf_counter()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one_request, host, port, args.model, token, prompt, args.max_tokens, args.temperature, args.top_k, args.timeout, args.no_thinking) for _ in range(args.requests)]
        for f in concurrent.futures.as_completed(futs):
            results.append(f.result())
    wall = time.perf_counter() - t0
    out = {
        "url": args.url, "model": args.model, "prompt": args.prompt,
        "concurrency": args.concurrency, "requests": args.requests,
        "max_tokens": args.max_tokens, "temperature": args.temperature,
        "summary": summarize(results, wall), "results": results,
    }
    print(json.dumps(out, indent=2))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
