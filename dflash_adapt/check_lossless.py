"""Lossless check: with an adapted draft the greedy output of the pair must be
byte-identical to the bare target.  Run against two servers (target alone,
then target + adapted draft) and compare the printed sha256.

Usage::

    python -m dflash_adapt.check_lossless --label target
    python -m dflash_adapt.check_lossless --label adapted
    python -m dflash_adapt.check_lossless --compare target.txt adapted.txt
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request

PROMPT = ("Write a Python function that computes the greatest common divisor "
          "of two numbers with the Euclidean algorithm, and explain its time "
          "complexity.")
PROMPTS = {
    "gcd": PROMPT,
    "hashmap": "Explain how a hash map handles collisions, with a short Python example.",
    "merge": ("Write a Python function that merges two sorted lists into one sorted list "
              "and state its time complexity."),
    "binary": ("Write a Python function that performs binary search on a sorted list, "
               "explain how it works and give three test cases."),
    "closure": "Explain Python closures with an example and describe one common pitfall.",
}


def first_divergence(a, b):
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return i, a[max(0, i - 60):i + 60], b[max(0, i - 60):i + 60]


def greedy(url, max_tokens, thinking, prompt=PROMPT):
    body = json.dumps({
        "model": "x", "stream": False, "max_tokens": max_tokens, "temperature": 0,
        "top_k": 1, "seed": 0,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=600).read())
    msg = d["choices"][0]["message"]
    text = (msg.get("reasoning_content") or msg.get("thinking") or "") + "\n" + (msg.get("content") or "")
    return text, d.get("usage", {}).get("completion_tokens"), time.time() - t0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:1234/v1/chat/completions")
    ap.add_argument("--label", help="run the check and save the output to <label>.txt")
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--prompt", choices=sorted(PROMPTS), default="gcd", help="which built-in prompt to use")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="compare two saved outputs")
    a = ap.parse_args(argv)
    if a.compare:
        ta = open(a.compare[0], encoding="utf-8").read()
        tb = open(a.compare[1], encoding="utf-8").read()
        da, db = hashlib.sha256(ta.encode("utf-8")).hexdigest(), hashlib.sha256(tb.encode("utf-8")).hexdigest()
        print(f"{a.compare[0]} {da}\n{a.compare[1]} {db}")
        if da == db:
            print("LOSSLESS: PASS (byte-identical)")
            return 0
        i, xa, xb = first_divergence(ta, tb)
        print(f"LOSSLESS: differs; first divergence at character {i} of {len(ta)} "
              f"({100 * i / max(1, len(ta)):.0f} %)\n  A: {xa!r}\n  B: {xb!r}")
        return 1
    if not a.label:
        ap.error("--label or --compare is required")
    text, ct, dt = greedy(a.url, a.max_tokens, a.thinking, PROMPTS[a.prompt])
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    with open(a.label + ".txt", "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[{a.label}] {dt:.1f}s | completion_tokens={ct} | sha256 {sha} | chars {len(text)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
