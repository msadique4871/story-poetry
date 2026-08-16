#!/usr/bin/env python3
"""Generate the HyperFrames master composition (index.html) for a story short.

Inputs:
  assets/narration/karaoke.json   (word-level timing, from gen_assets.py)
  compositions/scenes.json        (scene defs: file, narration cue phrase, tail)

Each scene starts at the word-time of its narration cue phrase, so hard cuts
stay glued to the voice even after the real Kaggle whisper timing replaces
the estimate. Output is a 1080x1920 master with:
  * scene track (GSAP timelines per frame, hyperframes contract)
  * narration track (starts at NARR_START)
  * faint BGM track (loop, volume BGM_VOL)
  * centered line-by-line caption overlay (whole line fades in/out,
    driven by window.__karaoke line timings only)

Usage: python tools/gen_composition.py
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NARR = os.path.join(ROOT, "assets", "narration")
KARAOKE = os.path.join(NARR, "karaoke.json")
SCENES = os.path.join(ROOT, "compositions", "scenes.json")
INDEX = os.path.join(ROOT, "index.html")

NARR_START = 0.6
NARR_OFFSET = NARR_START
BGM_VOL = 0.16
OUTRO_TAIL = 3.5
SLUG = os.path.basename(ROOT)
NARR_WAV = f"{SLUG}-narration.wav"

FONT_HREF = 'https://fonts.googleapis.com/css2?family=Montserrat:wght@700;900&family=IBM+Plex+Mono:wght@500&display=swap'

CAPTION_CSS = """
      #cap-stage { position: absolute; left: 4%; width: 92%; top: 50%; height: 0;
        pointer-events: none; z-index: 41; }
      #cap-stage .cap-row { position: absolute; left: 50%; top: 0;
        transform: translateX(-50%) translateY(-50%);
        max-width: 100%;
        text-align: center; font-family: "Montserrat", sans-serif; font-weight: 900;
        font-size: 58px; line-height: 1.2; letter-spacing: -0.02em;
        color: #f6f5f0;
        text-shadow: 0 2px 14px rgba(0, 0, 0, 0.85), 0 0 2px rgba(0, 0, 0, 0.9);
        will-change: opacity; }
"""

CAPTION_JS = r"""
    <script>
      (function () {
        var karaoke = window.__karaoke;
        if (!karaoke || !karaoke.lines || !karaoke.lines.length) return;
        var OFF = window.__narrOffset || 0;
        var stage = document.getElementById("cap-stage");
        var rows = [];
        for (var i = 0; i < karaoke.lines.length; i++) {
          var row = document.createElement("div");
          row.className = "cap-row";
          row.id = "cap-row-" + i;
          row.textContent = karaoke.lines[i].text.replace(/\s+$/, "");
          stage.appendChild(row);
          rows.push(row);
        }

        var tl = window.__timelines["root"];
        var FADE_IN = 0.26, FADE_OUT = 0.2, LEAD = 0.14;

        for (var i = 0; i < rows.length; i++) {
          var line = karaoke.lines[i];
          var entry = Math.max(0, line.t + OFF - LEAD);
          var next = i + 1 < karaoke.lines.length ? karaoke.lines[i + 1].t + OFF
                                                  : line.t + OFF + line.dur + 0.4;
          var exit = Math.max(entry + FADE_IN + 0.1, next - LEAD - FADE_OUT);
          gsap.set(rows[i], { opacity: 0 });
          tl.to(rows[i], { opacity: 1, duration: FADE_IN, ease: "power1.out" }, entry);
          tl.to(rows[i], { opacity: 0, duration: FADE_OUT, ease: "power1.in" }, exit);
        }

        if (window.__ccHide && window.__ccHide.length) {
          for (var h = 0; h < window.__ccHide.length; h++) {
            var ws = window.__ccHide[h][0], we = window.__ccHide[h][1];
            tl.fromTo(stage, { opacity: 1 }, { opacity: 0, duration: 0.01 }, ws + 0.01);
            tl.fromTo(stage, { opacity: 0 }, { opacity: 1, duration: 0.01 }, we + 0.01);
          }
        }
      })();
    </script>
"""


def norm(tok):
    return re.sub(r"[^a-z0-9']", "", tok.lower().replace("\u2019", "'"))


def clean_tokens(tokens):
    return [t for t in tokens if norm(t)]


def find_cue(karaoke, phrase):
    tokens = clean_tokens(re.findall(r"[\w']+", phrase.lower()))
    if not tokens:
        return None
    flat = []
    for ln in karaoke["lines"]:
        for w in ln["words"]:
            n = norm(w["text"])
            if n:
                flat.append((w["t"], n))
    for j in range(len(flat) - len(tokens) + 1):
        if all(flat[j + k][1] == tokens[k] for k in range(len(tokens))):
            return flat[j][0]
    return None


def main():
    with open(KARAOKE) as f:
        karaoke = json.load(f)
    with open(SCENES) as f:
        scenes = json.load(f)
    if not scenes:
        sys.exit("scenes.json is empty")

    narration_end = NARR_START + karaoke["duration"]
    master_dur = round(narration_end + OUTRO_TAIL, 2)

    starts, warns = [], []
    for sc in scenes:
        if sc.get("cue"):
            t = find_cue(karaoke, sc["cue"])
            if t is None:
                t = None
                warns.append(f"'{sc['id']}': cue not found -> {sc['id']}")
            else:
                t = t + NARR_OFFSET
        else:
            t = narration_end
        starts.append(t)

    prev_end = 0.0
    schedule = []
    for i, sc in enumerate(scenes):
        start = 0.0 if i == 0 else starts[i]
        if starts[i] is None:
            start = max(0.0, prev_end - 1.2)
        if i == 0:
            start = 0.0
        nxt = starts[i + 1] if i + 1 < len(scenes) and starts[i + 1] is not None else master_dur
        if nxt is None:
            nxt = master_dur
        dur = round(nxt - start, 2)
        if sc.get("min") and dur < sc["min"]:
            dur = round(sc["min"], 2)
        schedule.append((sc, round(start, 2), dur))
        prev_end = start + dur

    divs, auds = [], []
    cc_hide = []
    for idx, (sc, start, dur) in enumerate(schedule):
        divs.append(
            f'      <div id="el-{sc["id"]}" data-composition-id="{sc["id"]}" '
            f'data-composition-src="{sc["src"]}" data-start="{start:.2f}" data-duration="{dur:.2f}" '
            f'data-track-index="{idx + 1}" data-width="1080" data-height="1920"></div>'
        )
        if sc.get("ccHide"):
            cc_hide.append([round(start, 2), round(start + dur, 2)])

    auds.append(
        f'    <audio id="narration" src="assets/narration/{NARR_WAV}" '
        f'data-start="{NARR_START:.2f}" data-duration="{karaoke["duration"]:.2f}" '
        f'data-track-index="30" data-volume="1"></audio>'
    )
    auds.append(
        f'    <audio id="bgm" src="assets/audio/bgm.wav" data-start="0" '
        f'data-duration="{master_dur:.2f}" data-track-index="31" data-volume="{BGM_VOL:.2f}"></audio>'
    )

    html_lines = [
        "<!doctype html>",
        '<html lang="en">',
        "  <head>",
        '    <meta charset="UTF-8" />',
        '    <meta name="viewport" content="width=1080, height=1920" />',
        f"    <title>{SLUG}</title>",
        '    <script src="https://cdn.jsdelivr.net/npm/gsap@3.14.2/dist/gsap.min.js"></script>',
        f'    <link rel="preconnect" href="https://fonts.googleapis.com" />',
        f'    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />',
        f'    <link href="{FONT_HREF}" rel="stylesheet" />',
        "    <style>",
        "      * { margin: 0; padding: 0; box-sizing: border-box; }",
        "      html, body { margin: 0; width: 1080px; height: 1920px; overflow: hidden; background: #000; }",
        "      #root { position: relative; width: 1080px; height: 1920px; overflow: hidden; }",
        "      #root > div[data-composition-src] { position: absolute; inset: 0; }",
        CAPTION_CSS,
        "    </style>",
        "  </head>",
        "  <body>",
        f'    <div id="root" data-composition-id="root" data-start="0" data-width="1080" data-height="1920" data-duration="{master_dur:.2f}">',
    ] + divs + [
        '      <div id="cap-stage"></div>',
    ] + auds + [
        "    </div>",
        "    <script>",
        f"      window.__karaoke = {json.dumps(karaoke)};",
        f"      window.__narrOffset = {NARR_OFFSET:.2f};",
        f"      window.__ccHide = {json.dumps(cc_hide)};",
        "      window.__timelines = window.__timelines || {};",
        '      window.__timelines["root"] = gsap.timeline({ paused: true });',
        "    </script>",
        CAPTION_JS.replace("\\", "\\\\"),
        "  </body>",
        "</html>",
    ]

    with open(INDEX, "w") as f:
        f.write("\n".join(html_lines) + "\n")

    print(f"master: {master_dur:.2f}s ({len(scenes)} scenes) -> {INDEX}")
    for (sc, start, dur) in schedule:
        print(f"  {sc['id']:>12}  {start:>7.2f}s  {dur:>6.2f}s")
    for w in warns:
        print("WARN:", w)


if __name__ == "__main__":
    main()