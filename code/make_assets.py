"""Draw the Kaveri logo, page figures, link preview and LinkedIn set. Every score comes from a result file."""

import json
import math
import subprocess
import textwrap
from pathlib import Path

import numpy as np

from release_card import NAMES, TASKS, lang

OUT, POST = Path("release/Kaveri/assets"), Path("release/linkedin")
INK, GREY, LINE, PALE, TEAL, GOLD, DOT = "#12262C", "#56676C", "#D5DEDF", "#F3F7F7", "#00857B", "#C97400", "#B4C1C4"
SANS = "Helvetica Neue"
W, H, M = 1080, 1350, 80
CAP = 3e8  # size group for the Belebele place
WORDS = [("कावेरी", "Kohinoor Devanagari"), ("কাবেরী", "Kohinoor Bangla"), ("ਕਾਵੇਰੀ", "Mukta Mahee"), ("કાવેરી", "Kohinoor Gujarati"), ("କାବେରୀ", "Oriya Sangam MN"),
         ("காவிரி", "Mukta Malar"), ("కావేరి", "Kohinoor Telugu"), ("ಕಾವೇರಿ", "Noto Sans Kannada"), ("കാവേരി", "Malayalam Sangam MN"), ("کاویری", "Noto Nastaliq Urdu"),
         ("Kaveri", SANS), ("Cauvery", SANS)]
ORDER = {"BitextMining": "Matching translations", "Classification": "Classification", "Clustering": "Clustering",
         "PairClassification": "Sentence-pair meaning", "Reranking": "Reranking", "Retrieval": "Retrieval", "STS": "Meaning match"}
A = "M160 60 V196 C160 292 366 256 366 452"
B = "M366 60 C366 256 160 220 160 316 V452"


def load(p):
    return json.loads(Path(p).read_text())


def text(x, y, s, size, fill=INK, weight=400, anchor="start", font=SANS, space=0):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="\'{font}\'" font-weight="{weight}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" letter-spacing="{space}" xml:space="preserve">{s}</text>')


def head(x, y, s, size, fill=INK, anchor="start"):
    return text(x, y, s, size, fill, 700, anchor, space=round(-size * .018, 2))


def rows_of(x, y, rows, size, gap, fill=GREY, **k):
    return "".join(text(x, y + i * gap, r, size, fill, **k) for i, r in enumerate(rows))


def rect(x, y, w, h, fill="#fff", edge="none", r=6, thick=2):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="{thick}"/>'


def line(x1, y1, x2, y2, color=LINE, w=2):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}"/>'


def arrow(points, color=INK, w=3):
    (x0, y0), (x1, y1) = points[-2], points[-1]
    dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
    path = " L".join(f"{x:.1f} {y:.1f}" for x, y in points[:-1]) + f" L{x1 - 9 * dx:.1f} {y1 - 9 * dy:.1f}"
    tip = f"{x1:.1f},{y1:.1f} {x1 - 13 * dx - 7 * dy:.1f},{y1 - 13 * dy - 7 * dx:.1f} {x1 - 13 * dx + 7 * dy:.1f},{y1 - 13 * dy + 7 * dx:.1f}"
    return f'<path d="M{path}" stroke="{color}" stroke-width="{w}" fill="none"/><polygon points="{tip}" fill="{color}"/>'


def mark(x, y, size, one=TEAL, two=GOLD, name="m"):
    """The K: two streams crossing. The gap is a mask, so it works on any background."""
    return f'''<g transform="translate({x},{y}) scale({size / 512})"><mask id="{name}" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">
<rect width="512" height="512" fill="#fff"/><path d="{B}" stroke="#000" stroke-width="88" fill="none"/></mask>
<g mask="url(#{name})"><path d="{A}" stroke="{one}" stroke-width="62" fill="none"/></g><path d="{B}" stroke="{two}" stroke-width="62" fill="none"/></g>'''


def words(x, y, dx, dy, cols, size):
    out = ""
    for i, (w, f) in enumerate(WORDS):  # Urdu, English letters and English take the add-on path
        out += text(x + (i % cols) * dx, y + (i // cols) * dy, w, size, TEAL if i < 9 else GOLD, 500, "middle", f)
    return out


def trio(x, y, which, size, gap, fill=INK):
    return "".join(text(x + i * gap, y, WORDS[j][0], size, fill, 500, "middle", WORDS[j][1]) for i, j in enumerate(which))


def save(path, w, h, body, bg="#ffffff", scale=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    back = f'<rect width="{w}" height="{h}" fill="{bg}"/>' if bg else ""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">{back}{body}</svg>\n'
    if path.suffix == ".svg":
        path.write_text(svg)
    else:
        subprocess.run(["rsvg-convert", "-z", str(scale), "-o", str(path)], input=svg.encode(), check=True)


# ---------- architecture, in three panels ----------

def switch_panel(x, y, w=440):
    s = rect(x, y, w, 380, PALE, LINE) + head(x + 28, y + 50, "Script switch", 30)
    s += rows_of(x + 28, y + 92, ["Does the text contain any", "Indic-script token?"], 25, 33)
    for i, (label, which, g, c) in enumerate((("Yes", (0, 5), "g = 0", TEAL), ("No", (10, 9), "g = 1", GOLD))):
        t = y + 152 + i * 106
        s += rect(x + 28, t, w - 56, 88, "#fff", c, thick=3) + text(x + 48, t + 54, label, 26, INK, 700)
        s += trio(x + 152, t + 53, which, 25, 100) + head(x + w - 48, t + 54, g, 28, anchor="end")
    return s


def weight_panel(x, y, w=440):
    s = rect(x, y, w, 452, PALE, LINE) + head(x + 28, y + 50, "Inside every weight", 30)
    top, low, xs, plus, ys = y + 118, y + 212, x + 42, x + 352, x + 412
    s += text(xs, (top + low) / 2 + 10, "x", 32, INK, 700, "middle") + text(ys, top + 10, "y", 32, INK, 700, "middle")
    s += arrow([(xs + 16, top + 47), (xs + 34, top + 47), (xs + 34, top), (x + 150, top)], TEAL) + arrow([(xs + 16, top + 47), (xs + 34, top + 47), (xs + 34, low), (x + 104, low)], GOLD)
    s += rect(x + 150, top - 30, 120, 60, "#fff", TEAL, thick=3) + head(x + 210, top + 11, "W", 30, anchor="middle") + arrow([(x + 270, top), (plus - 22, top)], TEAL)
    s += rect(x + 104, low - 30, 66, 60, "#fff", GOLD, thick=3) + head(x + 137, low + 11, "D", 30, anchor="middle") + arrow([(x + 170, low), (x + 200, low)], GOLD)
    s += rect(x + 200, low - 30, 66, 60, "#fff", GOLD, thick=3) + head(x + 233, low + 11, "U", 30, anchor="middle") + line(x + 266, low, plus - 22, low, GOLD, 3)
    s += arrow([(plus, low - 22), (plus, top + 22)], GOLD)
    for cy, t, c in ((top, "+", INK), (low, "g", GOLD)):
        s += f'<circle cx="{plus}" cy="{cy}" r="22" fill="#fff" stroke="{c}" stroke-width="3"/>' + head(plus, cy + 9, t, 28, anchor="middle")
    s += arrow([(plus + 22, top), (ys - 14, top)])
    s += head(x + w / 2, y + 302, "y = W x + g · U D x", 32, anchor="middle") + line(x + 28, y + 328, x + w - 28, y + 328)
    s += rect(x + 28, y + 350, 18, 18, TEAL, r=2) + text(x + 58, y + 367, "W: main weights, 43.1M", 24)
    s += rect(x + 28, y + 388, 18, 18, GOLD, r=2) + text(x + 58, y + 405, "U, D: rank-16 add-on, 2.2M", 24)
    return s


def encoder_panel(x, y, w=440):
    cx, s, t = x + w / 2, "", y

    def box(t, h, label, sub="", fill="#fff", ink=INK, inset=0):
        b = rect(x + inset, t, w - 2 * inset, h, fill, INK if fill == "#fff" else "none")
        return b + text(cx, t + h / 2 + (9 if not sub else -4), label, 26, ink, 500, "middle") + (text(cx, t + h / 2 + 26, sub, 21, GREY if fill == "#fff" else "#C8D6D8", anchor="middle") if sub else "")
    s += box(t, 60, "Tokenizer, 65,536 tokens") + arrow([(cx, t + 60), (cx, t + 92)])
    s += box(t + 92, 78, "Embeddings", "words and positions, 384 wide") + arrow([(cx, t + 170), (cx, t + 206)])
    s += rect(x, t + 206, w, 394, PALE, TEAL, thick=3) + head(x + 24, t + 246, "Encoder layer", 26) + head(x + w - 24, t + 246, "× 10", 30, TEAL, "end")
    s += box(t + 268, 78, "Self-attention", "12 heads", inset=24) + arrow([(cx, t + 346), (cx, t + 370)]) + box(t + 370, 46, "Add and normalise", inset=24) + arrow([(cx, t + 416), (cx, t + 440)])
    s += box(t + 440, 78, "Feed-forward", "384 to 1,536 to 384", inset=24) + arrow([(cx, t + 518), (cx, t + 536)]) + box(t + 536, 46, "Add and normalise", inset=24)
    s += arrow([(cx, t + 600), (cx, t + 634)]) + box(t + 634, 60, "Mean pooling") + arrow([(cx, t + 694), (cx, t + 724)]) + box(t + 724, 60, "Scale to length 1") + arrow([(cx, t + 784), (cx, t + 814)])
    return s + box(t + 814, 70, "One vector, 384 numbers", fill=INK, ink="#fff")


# ---------- slides ----------

TOTAL = 8


def slide(n, title, sub, note):
    note = textwrap.wrap(note, 80)
    s = mark(M - 20, 44, 66, name=f"h{n}") + text(M + 42, 88, "Kaveri", 32, INK, 500) + text(W - M, 88, f"{n} / {TOTAL}", 25, GREY, anchor="end") + line(M, 122, W - M, 122)
    return s + head(M, 212, title, 62) + text(M, 262, sub, 30, GREY) + rows_of(M, H - 56 - (len(note) - 1) * 32, note, 24, 32)


def bars(rows, x, y, w, step, thick, size):
    out, left = "", x + size * 5.8
    full = w - size * 5.8 - size * 2.6
    for i, (n, v) in enumerate(rows):
        t, end = y + i * step, left + full * v / 100
        out += text(x, t + thick / 2 + size * .35, n, size) + rect(left, t, full * v / 100, thick, TEAL, r=3) + text(end + size * .5, t + thick / 2 + size * .35, f"{v:.1f}", size, INK, 500)
    return out + line(left, y - 10, left, y + (len(rows) - 1) * step + thick + 10, INK)


def main():
    board = load("data/mteb-indic-board.json")
    groups = {}
    for p in Path("results/indic20").glob("small--*.json"):
        d = load(p)
        groups.setdefault(d["type"], []).append(100 * d["score"])
    assert sum(map(len, groups.values())) == 20
    mine = [float(np.mean(groups[k])) for k in ORDER]
    ind = {t: {lang(k): 100 * v for k, v in load(f"results/indic/kaveri10--{t}.json")["scores"].items()} for t in TASKS}
    ms = load("results/release-int8.json")["query_ms_median_mac_cpu"]
    match = [r for r in load("runs/kannada-full/small/summary.json")["log"]][-1]["match"]
    public = load("data/public-scores.json")["BelebeleRetrieval"]
    mean = lambda x: float(np.mean(list(x)))  # noqa: E731
    search = mean(ind["BelebeleRetrieval"].values())
    group = [v[1] for v in public.values() if v[0] and v[0] <= CAP]
    hidden = sum(v[1] > search for v in public.values() if not v[0])
    assert max(group) < search
    print("Belebele place", 1 + sum(v[1] > search for v in public.values()), "of", len(public) + 1, "| up to 300M: 1 of", len(group) + 1, "| size unknown and higher", hidden)
    english = {p.stem.split("--")[1]: load(p) for p in Path("results/mteb").glob("kaveri10--*.json")}
    kinds = {}
    for n, d in english.items():
        kinds.setdefault(d["type"], []).append(100 * d["score"])
    twenty = {load(p)["task"] for p in Path("results/indic20").glob("small--*.json")}
    count = len(twenty | set(english) | set(TASKS)) + 1  # IndicQA is run outside MTEB
    print("public tasks", count, "=", len(twenty), "MTEB Indic +", len(set(english) - twenty), "English +", sorted(set(TASKS) - twenty - set(english)), "+ IndicQA", {k: len(v) for k, v in kinds.items()})

    # logo and page figures
    save(OUT / "logo.svg", 512, 512, mark(0, 0, 512), None)
    save(OUT / "logo.png", 512, 512, mark(0, 0, 512), None)
    save(OUT / "logo-tile.png", 512, 512, mark(46, 46, 420))
    for name, ink in (("wordmark-dark", "#ffffff"), ("wordmark-light", INK)):
        save(OUT / f"{name}.png", 1130, 400, mark(-20, 0, 400, name="w") + head(350, 285, "Kaveri", 240, ink), None)
    save(OUT / "banner.png", 1600, 440, mark(40, 70, 210) + head(240, 222, "Kaveri", 136) + rows_of(84, 326, ["A small embedding model for Indic search"], 36, 46, INK)
         + text(84, 374, "13 Indian languages and English", 30, GREY) + line(850, 80, 850, 360) + words(950, 140, 176, 106, 4, 39))
    save(OUT / "social.png", 1200, 630, mark(44, 56, 170) + head(206, 180, "Kaveri", 112) + rows_of(80, 312, ["A small embedding model", "for Indic search"], 42, 54, INK, weight=500)
         + rows_of(80, 440, ["13 Indian languages and English", "45.3M parameters, MIT licence"], 29, 42) + line(650, 90, 650, 540) + words(745, 160, 176, 120, 3, 39))
    save(OUT / "architecture.png", 1200, 1000, switch_panel(70, 58) + arrow([(290, 438), (290, 490)]) + weight_panel(70, 490)
         + arrow([(510, 610), (570, 610), (570, 461), (638, 461)]) + encoder_panel(640, 58, 490))
    ranked = sorted(((NAMES[k], v) for k, v in ind["BelebeleRetrieval"].items()), key=lambda r: -r[1])
    assert len(ranked) == 13
    save(OUT / "languages.png", 1600, 860, head(60, 84, "Search quality in 13 Indian languages", 44) + text(60, 128, "Belebele, nDCG@10, out of 100. Higher is better.", 27, GREY) + bars(ranked, 60, 170, 1480, 50, 28, 27))

    pages = []
    # 1. cover
    s = mark(M - 44, 100, 230, name="c") + head(M - 6, 470, "Kaveri", 176) + rows_of(M, 550, ["A small embedding model for Indic search"], 42, 50, INK, weight=500)
    s += text(M, 604, "13 Indian languages and English, including English-letter typing", 30, GREY) + line(M, 650, W - M, 650)
    s += words(M + 105, 726, 237, 86, 4, 45) + text(M, 960, "“Kaveri” in ten scripts, and its two English spellings", 25, GREY) + line(M, 992, W - M, 992)
    for i, (a, b) in enumerate(((str(count), ["public benchmark", "tasks tested"]), ("No. 1", ["on Belebele, of models", "up to 300M parameters"]),
                                (f"{mean(ind['DakshinaBitextMining'].values()):.1f}", ["Dakshina spellings,", f"{len(ind['DakshinaBitextMining'])} languages"]))):
        s += head(M + i * 330, 1078, a, 60) + rows_of(M + i * 330, 1124, b, 28, 36)
    pages.append(("cover", s + line(M, 1204, W - M, 1204) + text(M, 1262, "huggingface.co/apracv/kaveri-embedding-45m", 28, INK, 500)))

    # 2. what is different
    s = slide(2, "What is different", "Four design choices", "Fine-tuned from Indic E5 Small. Training data, credits and limits are on the model page.")
    items = (("It switches by script", ["The model checks the characters in each text and picks a path", "by itself. You never have to tell it the language."]),
             ("Native scripts stay untouched", ["The add-on is off whenever a text has Indic-script letters, so", "improving English-letter typing cannot change those results."]),
             ("Trained on casual spelling", ["English-letter spellings are pulled towards the same sentence", "in its own script, so “kaveri” lands near “कावेरी”."]),
             ("Small by copying a larger model", ["Cut from 12 layers to 10, then trained to copy the original.", f"Average match on unseen text in 13 languages: {match:.2f} out of 1."]))
    for i, (a, b) in enumerate(items):
        y = 330 + i * 226
        s += (line(M, y, W - M, y) if i else "") + head(M, y + 74, str(i + 1), 54, TEAL) + head(M + 90, y + 70, a, 38)
        if "कावेरी" in b[1]:
            pre, post = b[1].split("कावेरी")
            s += text(M + 90, y + 122, b[0], 29, GREY) + (f'<text x="{M + 90}" y="{y + 162}" font-size="29" fill="{GREY}" font-family="\'{SANS}\'" xml:space="preserve">{pre}<tspan font-family="\'Kohinoor Devanagari\'">कावेरी</tspan>{post}</text>')
        else:
            s += rows_of(M + 90, y + 122, b, 29, 40)
    pages.append(("what-is-different", s))

    # 3. architecture
    s = slide(3, "Architecture", "One encoder, with a switch in every weight", "Urdu is written in Arabic script, so it takes the add-on path (g = 1). Biases and normalisation switch the same way and are left out of the drawing.")
    s += encoder_panel(M, 322, 440) + switch_panel(560, 322) + arrow([(780, 702), (780, 752)]) + weight_panel(560, 752)
    pages.append(("architecture", s))

    # 4. everything it was tested on
    s = slide(4, f"Tested on {count} public tasks", "Average scores out of 100", "Every task is counted once: Belebele and IndicCrosslingualSTS are also part of MTEB Indic. We ran all tests ourselves. More detail is on the model page.")
    qa = load("results/release-int8.json")["indicqa-native"]["full"]
    lines = [("Indian languages", None, None), ("Belebele", f"Search, {len(ind['BelebeleRetrieval'])} languages", mean(ind["BelebeleRetrieval"].values())),
             ("Dakshina", f"English-letter spellings, {len(ind['DakshinaBitextMining'])} languages", mean(ind["DakshinaBitextMining"].values())),
             ("IndicSentiment", f"Sentiment, {len(ind['IndicSentimentClassification'])} languages", mean(ind["IndicSentimentClassification"].values())), ("IndicQA", "Search, Kannada", qa),
             ("MASSIVE", f"Intent, {len(ind['MassiveIntentClassification'])} languages", mean(ind["MassiveIntentClassification"].values())),
             ("IndicCrosslingualSTS", f"Meaning match, {len(ind['IndicCrosslingualSTS'])} languages", mean(ind["IndicCrosslingualSTS"].values())), ("MTEB Indic", "20 tasks in 7 groups", "slide 6"),
             ("English", None, None), ("NanoBEIR", "Search, 13 tasks", mean(100 * d["score"] for n, d in english.items() if n.startswith("Nano"))),
             ("MTEB tasks", f"Sentence similarity, {len(kinds['STS'])} tasks", mean(kinds["STS"])), ("MTEB tasks", f"Classification, {len(kinds['Classification'])} tasks", mean(kinds["Classification"])),
             ("MTEB tasks", f"Sentence pairs, {len(kinds['PairClassification'])} tasks", mean(kinds["PairClassification"])), ("MTEB tasks", f"Clustering, {len(kinds['Clustering'])} tasks", mean(kinds["Clustering"])),
             ("MTEB task", "Reranking, 1 task", mean(kinds["Reranking"]))]
    y = 330
    for a, b, v in lines:
        if b is None:
            s += text(M, y + 34, a, 26, TEAL, 700) + line(M, y + 52, W - M, y + 52, INK)
            y += 54
            continue
        s += text(M, y + 38, a, 28, INK, 500) + text(M + 330, y + 38, b, 26, GREY)
        s += head(W - M, y + 39, f"{v:.1f}", 32, anchor="end") if isinstance(v, float) else text(W - M, y + 38, v, 25, GREY, anchor="end")
        s += line(M, y + 57, W - M, y + 57)
        y += 58
    pages.append(("benchmarks", s))

    # 7. size against published search scores
    known = {k: v for k, v in public.items() if v[0]}
    s = slide(7, "Strong for its size", "Belebele search in 13 Indian languages. Up and left is better.",
              f"Scores other models published in MTEB’s results repository, 26 December 2026. We ran Kaveri ourselves. {len(public) - len(known)} models with no known size are left out, {hidden} of them higher. Scores under 30 are not drawn.")
    x0, x1, y0, y1 = 150, W - M, 1065, 345
    px = lambda v: x0 + (x1 - x0) * (math.log10(v) - math.log10(1.5e7)) / (math.log10(1e11) - math.log10(1.5e7))  # noqa: E731
    py = lambda v: y0 - (y0 - y1) * (v - 30) / 70  # noqa: E731
    s += rect(x0, y1, px(CAP) - x0, y0 - y1, PALE, r=0)
    for v in range(30, 101, 10):
        s += line(x0, py(v), x1, py(v)) + text(x0 - 16, py(v) + 9, str(v), 25, GREY, anchor="end")
    for v, n in ((3e7, "30M"), (1e8, "100M"), (3e8, "300M"), (1e9, "1B"), (1e10, "10B")):
        s += text(px(v), y0 + 40, n, 25, GREY, anchor="middle")
    s += text((x0 + x1) / 2, y0 + 82, "Parameters", 26, GREY, anchor="middle") + line(px(CAP), y1, px(CAP), y0, GREY)
    s += "".join(f'<circle cx="{px(v[0]):.1f}" cy="{py(v[1]):.1f}" r="8" fill="{DOT}" stroke="#fff" stroke-width="2"/>' for v in known.values() if v[1] >= 30)
    for k, n, dx, dy, an in (("cidcodes__indic-e5-small", "Indic E5 Small", 0, 36, "middle"), ("intfloat__multilingual-e5-small", "mE5 Small", -4, 36, "end"),
                             ("bharatgenai__Param2-Embedding-1.4B", "Param2 1.4B", 0, -18, "middle")):
        x, y = px(known[k][0]), py(known[k][1])
        s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{GREY}" stroke="#fff" stroke-width="2"/>' + text(x + dx, y + dy, n, 24, GREY, 500, an)
    x, y = px(45_334_272), py(search)
    s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="{TEAL}" stroke="#fff" stroke-width="4"/>' + head(x, y - 60, "Kaveri", 36, anchor="middle") + text(x, y - 28, f"{search:.1f}", 26, GREY, anchor="middle")
    pages.append(("size-vs-score", s))

    # 5. twenty tasks
    s = slide(6, "All 20 MTEB Indic tasks", "Average score in each group, out of 100",
              f"We ran the tasks ourselves. XQuAD, one of the two retrieval tasks, overlaps with Kaveri’s training data and lifts that average. Median of {len(board)} ranked models, many not built for Indian languages.")
    s += rect(M, 312, 26, 20, TEAL, r=3) + text(M + 38, 331, "Kaveri", 26) + line(M + 168, 306, M + 168, 338, INK, 5) + text(M + 184, 331, "Median of ranked models", 26)
    for i, (k, v) in enumerate(zip(ORDER, mine)):
        y, mid, full, n = 388 + i * 112, float(np.median([b[3][i] for b in board])), W - 2 * M - 120, len(groups[k])
        s += text(M, y + 14, ORDER[k], 30, INK, 500) + text(M + full, y + 14, f"{n} task{'s' * (n > 1)}", 24, GREY, anchor="end")
        s += rect(M, y + 30, full, 36, PALE, r=3) + rect(M, y + 30, full * v / 100, 36, TEAL, r=3) + line(M + full * mid / 100, y + 22, M + full * mid / 100, y + 74, INK, 5) + head(W - M, y + 61, f"{v:.1f}", 36, anchor="end")
    pages.append(("mteb-indic", s))

    # 6. every language
    s = slide(5, "Results by language", "Five tests, out of 100. Darker is higher.",
              "Belebele (nDCG@10), Dakshina (F1), IndicCrosslingualSTS (Spearman), MASSIVE and IndicSentiment (accuracy). Dash: not covered by the test.")
    left, cw, rh, top = M + 200, 144, 62, 372
    for j, c in enumerate(("Search", "Typed", "Meaning", "Intent", "Sentiment")):
        s += text(left + j * cw + cw / 2, 350, c, 26, INK, 500, "middle")
    tint = lambda v: "#" + "".join(f"{round(a + (b - a) * max(0, min(1, (v - 10) / 85))):02x}" for a, b in zip((244, 250, 249), (122, 203, 194)))  # noqa: E731
    for i, (c, n) in enumerate(NAMES.items()):
        s += text(M, top + i * rh + 41, n, 29, INK, 500)
        for j, t in enumerate(TASKS):
            v, x = ind[t].get(c), left + j * cw
            s += (rect(x + 1.5, top + i * rh + 1.5, cw - 3, rh - 3, tint(v), r=3) if v is not None else "") + text(x + cw / 2, top + i * rh + 41, f"{v:.1f}" if v is not None else "–", 28, INK if v is not None else GREY, anchor="middle")
    pages.append(("languages", s))

    # 7. try it
    s = slide(8, "Try it in your language", "Free to use, MIT licence", "Speed is the 8-bit version on an Apple Silicon Mac mini, using the CPU.")
    code = [("from sentence_transformers import SentenceTransformer", 0), ("", 0), ("model = SentenceTransformer(", 0), ('"apracv/kaveri-embedding-45m",', 1), ("trust_remote_code=True)", 1), ("", 0),
            ("q = model.encode(question,", 0), ('prompt_name="query")', 1), ("d = model.encode(passages,", 0), ('prompt_name="document")', 1), ("scores = model.similarity(q, d)", 0)]
    s += rect(M, 320, W - 2 * M, 540, PALE, LINE) + "".join(text(M + 34 + 60 * k, 384 + i * 43, c, 26, INK, 400, font="Menlo") for i, (c, k) in enumerate(code))
    for i, (a, b) in enumerate((("45.3M", "parameters in total"), ("47 MB", "8-bit download"), (f"{ms:.1f} ms", "per question"), ("512 tokens", "longest input"))):
        x, y = M + (i % 2) * 480, 900 + (i // 2) * 160
        s += line(x, y, x + 440, y) + head(x, y + 70, a, 50) + text(x, y + 112, b, 28, GREY)
    pages.append(("try-it", s))
    order = ["cover", "what-is-different", "architecture", "benchmarks", "languages", "mteb-indic", "size-vs-score", "try-it"]
    pages = [(n, dict(pages)[n]) for n in order]
    assert len(pages) == TOTAL

    for p in POST.glob("*.png"):
        p.unlink()
    svgs = []
    for i, (n, p) in enumerate(pages, 1):
        save(POST / f"{i}-{n}.png", W, H, p)
        svgs.append(POST / f".{i}.svg")
        save(svgs[-1], W, H, p)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(POST / "kaveri-carousel.pdf"), *map(str, svgs)], check=True)
    for f in svgs:
        f.unlink()
    print("match", match)


if __name__ == "__main__":
    main()
