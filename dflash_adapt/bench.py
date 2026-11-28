"""Decode benchmark with draft statistics.

Sends a fixed coding prompt to an OpenAI-compatible llama.cpp server and
reports the decode rate (completion tokens / wall time of the request) plus
the draft acceptance over the request, read from the deltas of the
``/metrics`` counters exposed with ``--metrics``:

    tau         = 1 + accepted / verification rounds   (tokens emitted per round)
    acceptance  = accepted / drafted

Usage::

    python -m dflash_adapt.bench --label adapted-1 [--repeat 3]
    python -m dflash_adapt.bench --no-contract      # temperature 0.6, chain from the server flags
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request

PROMPT = ("Implement a Python LRU cache class with get/put, O(1) operations, "
          "builtin OrderedDict forbidden. Include tests.")
BASE = "http://127.0.0.1:1234"


def counters(url):
    txt = urllib.request.urlopen(url + "/metrics", timeout=10).read().decode()
    val, pos = {}, {}
    for line in txt.splitlines():
        if line.startswith("#") or not line:
            continue
        name, _, rest = line.rpartition(" ")
        try:
            v = float(rest)
        except ValueError:
            continue
        if "{" in name:
            key, _, tag = name.partition("{")
            if key == "llamacpp:spec_decode_num_accepted_tokens_per_pos_total":
                pos[int(tag.split('"')[1])] = int(v)
            continue
        val[name] = v
    return {"acc": val.get("llamacpp:spec_decode_num_accepted_tokens_total", 0.0),
            "draft": val.get("llamacpp:spec_decode_num_draft_tokens_total", 0.0),
            "steps": val.get("llamacpp:spec_decode_num_drafts_total", 0.0),
            "pred": val.get("llamacpp:tokens_predicted_total", 0.0)}, pos


def draft_delta(c0, p0, c1, p1):
    d = {k: c1[k] - c0[k] for k in c0}
    if d["steps"] <= 0 or d["draft"] <= 0:
        return " | spec: no draft counters"
    tau = 1.0 + d["acc"] / d["steps"]
    n = max(p1) if p1 else -1
    curve = "/".join(f"{100 * (p1.get(i, 0) - p0.get(i, 0)) / d['steps']:.0f}" for i in range(n + 1))
    return (f" | tau={tau:.2f} acceptance={100 * d['acc'] / d['draft']:.1f}% "
            f"(drafted {d['draft']:.0f}, rounds {d['steps']:.0f}) per-position %: {curve}")


def run(url, label, a):
    body = {"model": "x", "stream": False, "max_tokens": a.max_tokens,
            "temperature": a.temp if a.temp is not None else (0.6 if a.no_contract else 1.0),
            "messages": [{"role": "user", "content": PROMPT}]}
    if not a.no_contract:
        body["top_p"] = a.top_p if a.top_p is not None else 0.95
        body["top_k"] = a.top_k if a.top_k is not None else 20
        body["min_p"] = a.min_p if a.min_p is not None else 0.0
    tag = f"T{body['temperature']:g} p{body.get('top_p', '-')} k{body.get('top_k', '-')} mp{body.get('min_p', '-')}"
    if a.no_contract:
        tag += " (no contract)"
    c0, p0 = counters(url)
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    dt = time.time() - t0
    c1, p1 = counters(url)
    if c1["steps"] == c0["steps"] and c1["pred"] != c0["pred"]:
        time.sleep(1.5)          # counters are published with a lag
        c1, p1 = counters(url)
    u = d.get("usage", {})
    pt, ct = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    print(f"[{label} | {tag}] {dt:.1f}s | prompt={pt} completion={ct} | "
          f"decode={ct / dt:.1f} t/s" + draft_delta(c0, p0, c1, p1), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", nargs="?", default="run")
    ap.add_argument("--url", default=BASE)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=700)
    ap.add_argument("--no-contract", action="store_true", help="send temperature only (server chain applies)")
    ap.add_argument("--temp", type=float)
    ap.add_argument("--top-p", type=float)
    ap.add_argument("--top-k", type=int)
    ap.add_argument("--min-p", type=float)
    a = ap.parse_args(argv)
    for i in range(a.repeat):
        run(a.url, f"{a.label}-{i + 1}" if a.repeat > 1 else a.label, a)
        time.sleep(1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
