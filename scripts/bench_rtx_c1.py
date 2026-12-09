import json, statistics, sys, time, urllib.request, concurrent.futures

BASE = "http://127.0.0.1:8000"
MODEL = "qwen4-35b-a3b"
OUT = sys.argv[1]
CONCS = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1]
PF_SIZES = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [2048, 8192, 32768]

CODE_PROMPTS = [
    "Write a Python module that implements a thread-safe LRU cache with per-entry TTL expiry, a memoizing decorator, type hints and unittest test cases.",
    "Implement a Dijkstra shortest-path solver in Rust over an adjacency-list graph read from a CSV file, with error handling and unit tests.",
    "Write a Go HTTP server that exposes a rate-limited JSON API for a todo list backed by SQLite, including middleware for request logging.",
    "Write a C program that parses a subset of JSON (objects, arrays, strings, numbers) into a tree and pretty-prints it back, without external libraries.",
    "Implement a trie-based autocomplete service in C++ with prefix search, frequency ranking and deletion, plus a small benchmark.",
    "Implement a Python asyncio web crawler that respects robots.txt, limits concurrency per domain, and stores pages in a local SQLite database.",
    "Write a Python FastAPI service with JWT authentication, role-based authorization and pytest tests for each endpoint.",
    "Implement a ring buffer based single-producer single-consumer queue in C++ with atomics, and explain the memory ordering choices.",
]
PROSE_PROMPTS = [
    "Write a long, detailed essay about the history of the printing press and how it changed European society between 1450 and 1700.",
    "Write a detailed account of how the Roman aqueducts were engineered, built and maintained, and what their decline meant for cities.",
    "Describe in detail the life cycle of a star from nebula to its possible end states, for an educated general reader.",
    "Write a thorough history of the spice trade and its role in shaping empires from antiquity to the eighteenth century.",
    "Write a detailed narrative history of the Apollo program, from Kennedy's speech to the last moon landing.",
    "Explain plate tectonics in detail, including the evidence that led to its acceptance and its role in earthquakes.",
    "Write a detailed essay on the Silk Road as a network of exchange in goods, religions, technologies and diseases.",
    "Describe the history of the Byzantine Empire, its institutions, and the reasons for its long survival.",
]
MATH_PROMPT = "Prove that there are infinitely many primes congruent to 3 modulo 4, and then find the smallest prime greater than 1000 that is congruent to 3 modulo 4, showing every step."

def req(body):
    r = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=600) as resp:
        d = json.loads(resp.read())
    dt = time.perf_counter() - t0
    tf = d.get("tensorfold") or {}
    u = d.get("usage") or {}
    return {
        "wall": dt,
        "comp": u.get("completion_tokens", 0),
        "prompt": u.get("prompt_tokens", 0),
        "tps": tf.get("tokens_per_second", u.get("completion_tokens", 0) / max(dt, 1e-6)),
        "ttft": tf.get("time_to_first_token", 0.0),
        "pf_s": tf.get("prefill_seconds", 0.0),
        "spec": d.get("speculative"),
    }

def run_decode(kind, prompts, c, temp, max_tokens=512, repeats=3):
    # warmup
    req({"model": MODEL, "temperature": temp, "top_p": 0.95 if temp > 0 else 1.0, "top_k": 20 if temp > 0 else 1,
         "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
         "messages": [{"role": "user", "content": prompts[0]}]})
    aggs, reqs, ttfts, tprs = [], [], [], []
    for rep in range(repeats):
        def one(i):
            salt = f"[run {rep}-{i}-{time.time_ns()}] "
            return req({"model": MODEL, "temperature": temp, "top_p": 0.95 if temp > 0 else 1.0, "top_k": 20 if temp > 0 else 1,
                        "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [{"role": "user", "content": salt + prompts[i % len(prompts)]}]})
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            outs = list(ex.map(one, range(c)))
        wall = time.perf_counter() - t0
        tot_tok = sum(o["comp"] for o in outs)
        aggs.append(tot_tok / wall)
        reqs.append(statistics.median([o["tps"] for o in outs]))
        ttfts.append(statistics.median([o["ttft"] for o in outs]))
        spec_tprs = [o["spec"]["tokens_per_round"] for o in outs if o.get("spec")]
        if spec_tprs:
            tprs.append(statistics.median(spec_tprs))
    row = {
        "kind": kind, "c": c, "temp": temp,
        "req_tps": round(statistics.median(reqs), 1),
        "agg_tps": round(statistics.median(aggs), 1),
        "ttft_s": round(statistics.median(ttfts), 3),
        "tok_per_round": round(statistics.median(tprs), 2) if tprs else None,
    }
    print(f"  {kind:5s} c={c:<2d} T={temp:<3} -> req={row['req_tps']:6.1f}  agg={row['agg_tps']:6.1f} tok/s  ttft={row['ttft_s']:.3f}s  tpr={row['tok_per_round']}", flush=True)
    return row

def run_prefill(target_tok, repeats=3):
    # ~10 tokens per sentence
    unit = "The rapid engineering of distributed Blackwell inference engines requires careful balancing of bandwidth, latency, and numeric fidelity. "
    pps, ttfts, ptks = [], [], []
    for rep in range(repeats):
        salt = f"Unique session {rep}-{time.time_ns()}. "
        # ~21 tokens per unit
        n_units = max(1, (target_tok - 40) // 21)
        prompt = salt + (unit * n_units) + "\nReply with just OK."
        o = req({"model": MODEL, "temperature": 0, "max_tokens": 16, "chat_template_kwargs": {"enable_thinking": False},
                 "messages": [{"role": "user", "content": prompt}]})
        pf_s = o["pf_s"] if o["pf_s"] > 0 else o["ttft"]
        pps.append(o["prompt"] / max(pf_s, 1e-6))
        ttfts.append(o["ttft"])
        ptks.append(o["prompt"])
    row = {
        "kind": "prefill", "target": target_tok,
        "actual_tokens": int(statistics.median(ptks)),
        "prefill_tps": round(statistics.median(pps), 1),
        "ttft_s": round(statistics.median(ttfts), 3),
    }
    print(f"  prefill ~{target_tok:<6d} (actual {row['actual_tokens']:<6d}) -> {row['prefill_tps']:8.1f} tok/s  ttft={row['ttft_s']:.3f}s", flush=True)
    return row

out = {"decode": [], "prefill": []}
for c in CONCS:
    out["decode"].append(run_decode("code", CODE_PROMPTS, c, 0.0))
    out["decode"].append(run_decode("code", CODE_PROMPTS, c, 1.0))
    out["decode"].append(run_decode("prose", PROSE_PROMPTS, c, 0.0))
    out["decode"].append(run_decode("prose", PROSE_PROMPTS, c, 1.0))
out["decode"].append(run_decode("math", [MATH_PROMPT], 1, 0.0, max_tokens=1024))
for sz in PF_SIZES:
    out["prefill"].append(run_prefill(sz))
with open(OUT, "w") as f:
    json.dump(out, f, indent=2)
