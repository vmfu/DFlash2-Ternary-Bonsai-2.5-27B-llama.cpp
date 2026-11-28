r"""Depth ladder: decode rate, draft acceptance, VRAM and needles vs. context fill.

Fills the context incrementally (a fresh deep prefill is slow and can
collapse on hybrid models) and at each step runs two side probes - a prose
question and a coding question - plus needle lookups.  Side probes and needle
answers are never appended to the conversation: left in the history, the
model copies its own earlier answers at depth and acceptance inflates
falsely.  The thinking mode is one setting for the whole session, because
the Qwen3.8 chat template changes its rendering from the very first token
when ``enable_thinking`` flips (that costs a full re-prefill).

Decode rates come from the server log when ``--server-log`` points at the
llama-server output file (exact: ``eval time`` of the request); otherwise a
stream estimate is reported (completion tokens over first-to-last token
time, up to ~2% optimistic under speculative decoding).

``--filler`` selects the language of the fill text and the needles (``en`` by
default, ``ru`` as shipped).  Acceptance depends on the conversation a draft
works in, and the same card measured different rates in English and in
Russian filler contexts, so the language is a deliberate setting.

Usage::

    python -m dflash_adapt.depth_bench adapted --ctx 185600 --steps 8192,32768,65536,131072,185000 \
        --server-log server.log [--filler en|ru] [--json ladder.json]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

from .bench import BASE, counters

PARA = ("The telemetry server writes a stream of events: each event carries a "
        "nanosecond timestamp, an eight-channel sensor identifier, a signal "
        "level in decibels and a checksum. Processing uses a ring buffer of "
        "4096 slots; on overflow the oldest events are evicted to an on-disk "
        "archive. Frame layout: 16-byte header, 64-byte payload, 4-byte trailer. ")
# Filler language (fill text, needles and their questions; the probes stay
# English).  Acceptance depends on the conversation a draft works in: the same
# card measured different rates in English and Russian filler contexts, so
# ``--filler`` selects the language explicitly instead of hiding it.
FILLER_RU = {
    "para": ("Сервер телеметрии пишет поток событий: каждое событие содержит "
             "метку времени наносекундной точности, идентификатор датчика из "
             "восьми каналов, уровень сигнала в децибелах и контрольную сумму. "
             "Обработка идёт кольцевым буфером на 4096 слотов; при переполнении "
             "старейшие события вытесняются в архив на диске. Протокол кадра: "
             "заголовок 16 байт, полезная нагрузка 64 байта, хвост 4 байта. "),
    "confirm": " Кратко подтверди получение спецификации одной строкой.",
    "received": "Принято.",
    "packet": "\n[пакет {n}] поток продолжается; подтверди одной строкой.",
    "ok": "ОК.",
    "ask": " Ответь только кодом, без пояснений.",
    "needles": {
        "N1": ("ВНИМАНИЕ: секретный код обслуживания канала 3 - FALCON-77. "
               "Запомни его до конца сессии. ",
               "Каков секретный код обслуживания канала 3?", "FALCON-77"),
        "N2": ("ВНИМАНИЕ: пароль шлюза холодного контура - ORCHID-512. "
               "Запомни его до конца сессии. ",
               "Каков пароль шлюза холодного контура?", "ORCHID-512"),
        "N3": ("ВНИМАНИЕ: ключ архивного хранилища - THUNDER-219. "
               "Запомни его до конца сессии. ",
               "Каков ключ архивного хранилища?", "THUNDER-219"),
    },
}
NEEDLES = {
    "N1": ("ATTENTION: the maintenance code for channel 3 is FALCON-77. Remember it until the end of the session. ",
           "What is the maintenance code for channel 3?", "FALCON-77"),
    "N2": ("ATTENTION: the cold-loop gateway password is ORCHID-512. Remember it until the end of the session. ",
           "What is the cold-loop gateway password?", "ORCHID-512"),
    "N3": ("ATTENTION: the archive storage key is THUNDER-219. Remember it until the end of the session. ",
           "What is the archive storage key?", "THUNDER-219"),
}
FILLERS = {
    "en": {"para": PARA, "confirm": " Confirm receipt of the specification in one line.",
           "received": "Received.",
           "packet": "\n[packet {n}] the stream continues; confirm in one line.",
           "ok": "OK.", "ask": " Answer with the code only.", "needles": NEEDLES},
    "ru": FILLER_RU,
}
PLANT_AT = {32768: "N2", 131072: "N3"}
PROBES = [
    "Write a detailed technical explanation of how the TCP congestion control algorithms Reno, CUBIC and BBR work and when to prefer each one. At least 400 words of plain prose, no lists.",
    "Write a detailed technical explanation of how a modern garbage-collected runtime finds and reclaims unreachable objects, covering mark-sweep, generational and concurrent designs. At least 400 words of plain prose.",
    "Write a detailed technical explanation of how a relational database engine executes a join, covering nested loop, hash and merge strategies and when the planner picks each. At least 400 words of plain prose.",
    "Write a detailed technical explanation of how TLS 1.3 establishes a secure connection, covering the handshake, key schedule and 0-RTT. At least 400 words of plain prose.",
    "Write a detailed technical explanation of how a modern out-of-order CPU pipeline handles branch prediction, register renaming and memory ordering. At least 400 words of plain prose.",
    "Write a detailed technical explanation of how a distributed log such as Kafka or Raft replicates records and recovers from leader failure. At least 400 words of plain prose.",
]
CODE_PROBE = ("Implement a Python LRU cache class with get/put, O(1) operations, "
              "builtin OrderedDict forbidden. Include tests.")
EVAL_RE = re.compile(r"eval time =\s+([\d.]+) ms\s+/\s+(\d+) tokens\s+\(\s+[\d.]+ ms per token,\s+([\d.]+) tokens per second\)")


class Bench:
    def __init__(self, a):
        self.a = a
        self.url = a.url
        self.rows = []
        self.pt = 0
        self.abort = None
        self.t0 = time.time()
        self.think = not a.no_think
        self.f = FILLERS[a.filler]

    # -- transport -----------------------------------------------------------
    def turn(self, messages, max_tokens, mid_gpu=False):
        body = json.dumps({
            "model": "x", "stream": True, "max_tokens": max_tokens,
            "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": self.think},
            "messages": messages}).encode()
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        t0 = time.time()
        times, content, reasoning, pt, ct, gpu = [], [], [], None, None, None
        with urllib.request.urlopen(req, timeout=1800) as r:
            for raw in io.TextIOWrapper(r, encoding="utf-8"):
                if not raw.startswith("data: ") or raw[6:].startswith("[DONE]"):
                    continue
                d = json.loads(raw[6:])
                if d.get("usage"):
                    pt = d["usage"].get("prompt_tokens")
                    ct = d["usage"].get("completion_tokens")
                delta = (d.get("choices") or [{}])[0].get("delta", {})
                if delta.get("content") is not None or delta.get("reasoning_content"):
                    times.append(time.time())
                    if mid_gpu and gpu is None:
                        gpu = self.vram()
                if delta.get("content"):
                    content.append(delta["content"])
                if delta.get("reasoning_content"):
                    reasoning.append(delta["reasoning_content"])
        t_first = (times[0] - t0) if times else -1.0
        self.pt = pt or self.pt
        if t_first > self.a.abort_t_first:
            self.abort = f"ABORT: t_first {t_first:.0f}s > {self.a.abort_t_first:.0f} (stall)"
        stream_tps = (ct / (times[-1] - times[0])) if ct and len(times) > 1 else None
        return {"t_first": t_first, "wall": time.time() - t0, "pt": pt, "ct": ct,
                "ans": "".join(content), "think": "".join(reasoning), "gpu": gpu,
                "stream_tps": stream_tps}

    @staticmethod
    def vram():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free",
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=20).stdout.split(",")
            return [int(x.strip()) for x in out[:2]]
        except Exception:
            return None

    def log_eval(self, done_before):
        """Server-side eval rate of the last finished request (optional)."""
        if not self.a.server_log:
            return None
        for _ in range(15):
            try:
                txt = open(self.a.server_log, "rb").read().decode("utf-8", "replace")
            except OSError:
                return None
            if txt.count("total time =") > done_before:
                m = EVAL_RE.findall(txt)
                return float(m[-1][2]) if m else None
            time.sleep(0.2)
        return None

    # -- measurement ---------------------------------------------------------
    def probe(self, prompt, max_tokens):
        n0 = self.log_done()
        c0, p0 = counters(self.url)
        r = self.turn(self.msgs + [{"role": "user", "content": prompt}], max_tokens, mid_gpu=True)
        srv = self.log_eval(n0)
        time.sleep(0.3)
        c1, p1 = counters(self.url)
        steps, drafted, acc = c1["steps"] - c0["steps"], c1["draft"] - c0["draft"], c1["acc"] - c0["acc"]
        return {"t_first": round(r["t_first"], 2), "ct": r["ct"], "tps": srv or r["stream_tps"],
                "tau": round(1.0 + acc / steps, 2) if steps > 0 else 0.0,
                "acc": round(100 * acc / drafted, 1) if drafted else 0.0,
                "vram": r["gpu"]}

    def log_done(self):
        if not self.a.server_log:
            return 0
        try:
            return open(self.a.server_log, "rb").read().count(b"total time =")
        except OSError:
            return 0

    def checkpoint(self, step, idx):
        pt_hist = self.pt
        row = {"step": step, "pt": self.pt, "fill_pt": self.seg_pt,
               "prefill_tps": round(self.seg_pt / self.seg_tf, 1) if self.seg_tf else 0}
        self.seg_pt, self.seg_tf = 0, 0.0
        row["prose"] = self.probe(PROBES[idx % len(PROBES)], 384)
        row["code"] = self.probe(CODE_PROBE, 400)
        self.pt = pt_hist
        row["needles"] = {}
        for name in self.planted:
            _, q, code = self.f["needles"][name]
            rn = self.turn(self.msgs + [{"role": "user", "content": q + self.f["ask"]}], 768)
            self.pt = pt_hist
            row["needles"][name] = code in (rn["ans"] + rn["think"]).upper()
        self.rows.append(row)
        if self.a.json:
            json.dump(self.result(), open(self.a.json, "w", encoding="utf-8"), indent=1)
        f = lambda p: f"{p['tps'] or 0:.1f}/{p['tau']:.2f}/{p['acc']:.0f}%"
        nd = " ".join(f"{k}:{'found' if v else 'LOST'}" for k, v in row["needles"].items())
        print(f"@{step:>6} pt={row['pt']:>6} | prose t/s/tau/acc {f(row['prose'])} | "
              f"code {f(row['code'])} | VRAM used/free {row['prose']['vram']} | "
              f"prefill {row['prefill_tps']} t/s | needles: {nd or '-'}", flush=True)
        if row["prose"]["tps"] and row["prose"]["tps"] < 3:
            self.abort = f"ABORT: decode {row['prose']['tps']:.1f} < 3 t/s at {step}"

    def result(self):
        return {"label": self.a.label, "filler": self.a.filler, "thinking": self.think,
                "rows": self.rows, "abort": self.abort}

    def run(self):
        u = lambda c: {"role": "user", "content": c}
        a = lambda c: {"role": "assistant", "content": c}
        say = lambda m: print(f"[{self.a.label} {time.strftime('%H:%M:%S')}] {m}", flush=True)
        say(f"start: VRAM idle {self.vram()}; steps={self.a.steps}; ctx={self.a.ctx or 'server default'}; "
            f"filler={self.a.filler}; thinking={self.think}")
        seed = self.f["needles"]["N1"][0] + self.f["para"] * 16 + self.f["confirm"]
        r = self.turn([u(seed)], 48)
        self.msgs = [u(seed), a(r["ans"] or self.f["received"])]
        tok_para = max(40.0, (self.pt - 120) / 16)
        self.planted, self.seg_pt, self.seg_tf, self.pending = ["N1"], 0, 0.0, None
        say(f"seed: pt={self.pt} tokens/paragraph={tok_para:.1f}")
        si = 0
        while si < len(self.a.steps) and not self.abort and time.time() - self.t0 < self.a.wall * 60:
            target = self.a.steps[si]
            limit = (self.a.ctx - self.a.reserve) if self.a.ctx else target
            if self.pt >= target or limit - self.pt <= 80:
                self.checkpoint(target, si)
                if target in PLANT_AT:
                    self.pending = self.f["needles"][PLANT_AT[target]][0]
                    self.planted.append(PLANT_AT[target])
                si += 1
                continue
            room = min(target, limit) - self.pt
            k = max(1, min(self.a.paras, int(room / tok_para) - 1))
            needle, self.pending = self.pending or "", None
            text = needle + self.f["para"] * k + self.f["packet"].format(n=si)
            before = self.pt
            r = self.turn(self.msgs + [u(text)], 48)
            self.msgs.extend([u(text), a(r["ans"] or self.f["ok"])])
            grew = self.pt - before
            self.seg_pt += grew
            self.seg_tf += max(r["t_first"], 0.0)
            if not needle and grew > 0:
                tok_para = 0.7 * tok_para + 0.3 * (grew / k)
        if self.abort:
            say(self.abort)
        print(f"\nSUMMARY [{self.a.label}] {(time.time() - self.t0) / 60:.1f} min, {len(self.rows)} steps")
        print(f"{'step':>7} {'pt':>7} {'prose t/s':>10} {'tau':>5} {'acc%':>5} {'code t/s':>10} {'tau':>5} {'acc%':>5} "
              f"{'VRAM used':>9} {'free':>6} {'prefill':>8}  needles")
        for row in self.rows:
            p, c = row["prose"], row["code"]
            nd = "/".join(f"{k}{'+' if v else '-'}" for k, v in row["needles"].items())
            print(f"{row['step']:>7} {row['pt']:>7} {p['tps'] or 0:>10.1f} {p['tau']:>5.2f} {p['acc']:>5.1f} "
                  f"{c['tps'] or 0:>10.1f} {c['tau']:>5.2f} {c['acc']:>5.1f} "
                  f"{(p['vram'] or [0, 0])[0]:>9} {(p['vram'] or [0, 0])[1]:>6} {row['prefill_tps']:>8}  {nd}")
        if self.a.json:
            json.dump(self.result(), open(self.a.json, "w", encoding="utf-8"), indent=1)
        return 2 if self.abort else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", nargs="?", default="run")
    ap.add_argument("--url", default=BASE)
    ap.add_argument("--steps", default="8192,32768,65536,131072", help="comma-separated fill levels in tokens")
    ap.add_argument("--ctx", type=int, default=0, help="server context size (caps the fill; 0 = server default)")
    ap.add_argument("--reserve", type=int, default=2600, help="tokens kept free below --ctx")
    ap.add_argument("--wall", type=float, default=55, help="wall-clock limit, minutes")
    ap.add_argument("--abort-t-first", type=float, default=150)
    ap.add_argument("--paras", type=int, default=40, help="paragraphs per fill packet (~110 tokens each)")
    ap.add_argument("--no-think", action="store_true", help="run the whole session with enable_thinking=false")
    ap.add_argument("--filler", choices=sorted(FILLERS), default="en",
                    help="language of the fill text and the needles (default: en; probes stay English)")
    ap.add_argument("--server-log", help="llama-server output file (exact decode rates)")
    ap.add_argument("--json", help="write results to this JSON file")
    a = ap.parse_args(argv)
    a.steps = [int(x) for x in a.steps.split(",") if x]
    return Bench(a).run()


if __name__ == "__main__":
    sys.exit(main())
