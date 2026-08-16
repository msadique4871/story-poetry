#!/usr/bin/env python3
"""Turn Kaggle whisper output into karaoke + SRT assets.

Reads  assets/narration/timing.json   (house format from the TTS kernel)
Writes assets/narration/karaoke.json   (word-level, for the caption burn)
       captions.srt                    (line-level sidecar)

--estimate: no timing.json yet? synthesize one from narration.txt so the
composition can be generated and CI-rendered before the Kaggle run.
Word timings are char-weighted estimates; real whisper timings replace them
with zero changes downstream.

Usage: python tools/gen_assets.py [--estimate]
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NARR = os.path.join(ROOT, "assets", "narration")
TIMING = os.path.join(NARR, "timing.json")
KARAOKE = os.path.join(NARR, "karaoke.json")
SRT = os.path.join(ROOT, "captions.srt")

WORDS_PER_SEC = 2.75          # fast storytelling pace (chatterbox)
CHAR_PER_WORD = 5.5
LINE_PAUSE = 0.22             # between whisper lines
PARA_PAUSE = 0.55             # between blank-line paragraphs
MIN_LINE = 0.8
SRT_OFFSET = 0.6              # narration starts at 0.6s in the master timeline

TOK = re.compile(r"[\w']+|[.,!?—:;…()]")
CC_LIMIT = 30           # max chars per caption row; longer whisper lines split


def split_line(text, limit=CC_LIMIT):
    parts, cur = [], ""
    for w in text.split():
        cand = (cur + " " + w).strip()
        if len(cand) <= limit or not cur:
            cur = cand
        else:
            parts.append(cur)
            cur = w
    if cur:
        parts.append(cur)
    return parts or [""]


def words_of(text):
    return [w for w in TOK.findall(text) if w.strip()]


def estimate_timing():
    with open(os.path.join(NARR, "narration.txt")) as f:
        paras = f.read().strip().split("\n\n")
    lines, cur_t, total = [], 0.0, 0.0
    for pi, para in enumerate(paras):
        for line in para.strip().split("\n"):
            if not line.strip():
                continue
            wds = words_of(line)
            dur = max(MIN_LINE, len(wds) / WORDS_PER_SEC + LINE_PAUSE)
            lines.append({"t": round(cur_t, 3), "dur": round(dur, 3), "text": line.strip()})
            cur_t += dur
        if pi < len(paras) - 1:
            cur_t += PARA_PAUSE
    total = cur_t
    with open(TIMING, "w") as f:
        json.dump({"01": {"duration": round(total, 3), "lines": lines}}, f, indent=2)
    print(f"estimated timing: {total:.2f}s, {len(lines)} lines -> {TIMING}")


def load_timing():
    with open(TIMING) as f:
        raw = json.load(f)
    if isinstance(raw, list):
        raw = raw[0]
    body = raw.get("01", raw if isinstance(raw, dict) and "lines" in raw else {})
    return body.get("duration", 0.0), body.get("lines", [])


def build_karaoke(duration, lines):
    out_lines = []
    for ln in lines:
        text = (ln.get("text") or "").strip()
        words = ln.get("words") or []
        if not words and text:
            t, d = ln["t"], ln["dur"]
            parts = split_line(text)
            wp = [words_of(p) for p in parts]
            weights = [sum(max(1, len(w)) for w in ws) for ws in wp]
            total_w = sum(weights)
            acc = t
            for pi, ws in enumerate(wp):
                pd = d * weights[pi] / total_w if total_w else d / len(wp)
                row_words = []
                wacc = 0.0
                for w, wt in zip(ws, [max(1, len(w)) for w in ws]):
                    wd = pd * wt / (weights[pi] or 1)
                    row_words.append({"t": round(acc + wacc, 3), "dur": round(wd, 3), "text": w})
                    wacc += wd
                out_lines.append({"t": round(acc, 3), "dur": round(pd, 3),
                                  "text": " ".join(ws), "words": row_words})
                acc += pd
        elif words:
            parts = split_line(text)
            cuts = []
            wi, budget, used = 0, 0, 0
            for part in parts:
                need = len(part)
                while wi < len(words) and used + len(words[wi]["text"]) < (budget + need):
                    used += len(words[wi]["text"])
                    wi += 1
                cuts.append(wi)
                budget += need
            prev = 0
            for ci in range(len(parts)):
                end = cuts[ci]
                seg = words[prev:end]
                if not seg and ci == 0:
                    seg = words[:1]
                    end = 1
                if seg:
                    out_lines.append({"t": round(seg[0]["t"], 3),
                                      "dur": round(sum(w["dur"] for w in seg), 3),
                                      "text": " ".join(w["text"] for w in seg).strip(),
                                      "words": seg})
                prev = end
            if prev < len(words):
                seg = words[prev:]
                out_lines.append({"t": round(seg[0]["t"], 3),
                                  "dur": round(sum(w["dur"] for w in seg), 3),
                                  "text": " ".join(w["text"] for w in seg).strip(),
                                  "words": seg})
        else:
            out_lines.append({"t": ln["t"], "dur": ln["dur"], "text": text, "words": []})
    return {"duration": round(duration, 3), "lines": out_lines}


def ts_srt(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def write_srt(karaoke):
    blocks = []
    for i, ln in enumerate(karaoke["lines"], 1):
        s = ln["t"] + SRT_OFFSET
        e = s + ln["dur"]
        blocks.append(f"{i}\n{ts_srt(s)} --> {ts_srt(e)}\n{ln['text']}\n")
    with open(SRT, "w") as f:
        f.write("\n".join(blocks))


def main():
    if "--estimate" in sys.argv or not os.path.exists(TIMING):
        estimate_timing()
    duration, lines = load_timing()
    karaoke = build_karaoke(duration, lines)
    with open(KARAOKE, "w") as f:
        json.dump(karaoke, f, indent=2)
    write_srt(karaoke)
    n_words = sum(len(l["words"]) for l in karaoke["lines"])
    print(f"karaoke: {duration:.2f}s, {len(lines)} lines, {n_words} words -> {KARAOKE}")
    print(f"srt: {len(lines)} cues -> {SRT}")


if __name__ == "__main__":
    main()