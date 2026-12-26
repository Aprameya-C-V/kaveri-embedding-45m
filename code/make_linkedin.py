"""Draw the light LinkedIn set and the link preview. Every score comes from a result file."""

import json
import math
import subprocess
import textwrap
from pathlib import Path

import numpy as np

from elo_estimate import estimate
from make_assets import B, NIGHT, OUT, POST, WORDS, mark, save
from release_card import NAMES, TASKS, lang

INK, GREY, LINE, PALE, TEAL, GOLD, DOT = NIGHT, "#55696E", "#DCE6E6", "#EEF7F5", "#00968A", "#D97E00", "#B9C7C9"
W, H, M = 1080, 1350, 72
ORDER = {"BitextMining": "Matching translations", "Classification": "Classification", "Clustering": "Clustering",
         "PairClassification": "Sentence-pair meaning", "Reranking": "Reranking", "Retrieval": "Retrieval", "STS": "Meaning match"}


def text(x, y, s, size, fill=INK, font="Avenir Next", weight=500, anchor="start"):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    font = ", ".join(f"'{f.strip()}'" for f in font.split(","))
    return f'<text x="{x:.1f}" y="{y:.1f}" font-family="{font}" font-weight="{weight}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" xml:space="preserve">{s}</text>'


def head(x, y, s, size, fill=INK, anchor="start"):
    return text(x, y, s, size, fill, "Baloo 2", 700, anchor)


def rows_of(x, y, rows, size, gap, fill=GREY, **k):
    return "".join(text(x, y + i * gap, r, size, fill, **k) for i, r in enumerate(rows))


def rect(x, y, w, h, fill, r=20, edge="none"):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}" fill="{fill}" stroke="{edge}" stroke-width="3"/>'


def line(x1, y1, x2, y2, color=LINE, w=2, dash=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>'


def slide(n, title, sub, note):
    note = textwrap.wrap(note, 76)
    s = mark(M - 18, 52, 78, TEAL, GOLD, f"h{n}") + head(M + 62, 108, "Kaveri", 44) + text(W - M, 106, f"{n} / 6", 28, GREY, anchor="end")
    s += "".join(head(M, 226 + i * 80, t, 76) for i, t in enumerate(title))
    y = 226 + (len(title) - 1) * 80
    return s + rows_of(M, y + 58, sub, 32, 44) + rows_of(M, H - 60 - (len(note) - 1) * 34, note, 25, 34)


def main():
    load = lambda p: json.loads(Path(p).read_text())  # noqa: E731
    board, active = load("data/mteb-indic-board.json"), load("data/mteb-indic-active.json")
    groups = {}
    for p in Path("results/indic20").glob("small--*.json"):
        d = load(p)
        groups.setdefault(d["type"], []).append(100 * d["score"])
    assert sum(map(len, groups.values())) == 20
    mine = [float(np.mean(groups[k])) for k in ORDER]
    elo = estimate(mine)
    place = 1 + sum(b[2] > elo for b in board)
    ind = {t: {lang(k): 100 * v for k, v in load(f"results/indic/kaveri10--{t}.json")["scores"].items()} for t in TASKS}
    ms = load("results/release-int8.json")["query_ms_median_mac_cpu"]
    size = 19_113_728
    pages = []

    # 1. cover
    s = f'<g transform="translate(470,-60) scale(1.75)"><path d="{B}" stroke="none" fill="none"/></g>' + mark(560, 40, 620, TEAL, GOLD, "big")
    s += head(M - 4, 330, "Kaveri", 190) + rows_of(M, 420, ["A small Indic embedding", "model for search"], 46, 60, INK, weight=600)
    s += rows_of(M, 560, ["13 Indian languages and English,", "even when typed in English letters."], 34, 48)
    for i, (w, f) in enumerate(WORDS):
        s += text(M + 78 + (i % 6) * 156, 770 + (i // 6) * 116, w, 62, TEAL if i < 9 else GOLD, f, 700, "middle")
    s += text(M, 950, "One word, “river”, in ten scripts, in English letters and in English", 27, GREY)
    s += rect(M, 1005, W - 2 * M, 240, PALE, 28)
    for i, (a, b) in enumerate(((f"~{place} of {len(board) + 1}", ["MTEB Indic,", "our estimate"]), ("45.3M", ["parameters", "in total"]), ("47 MB", ["8-bit", "download"]))):
        x = M + 40 + i * 322
        s += head(x, 1105, a, 62) + rows_of(x, 1155, b, 30, 38)
    pages.append(s + text(M, H - 50, "huggingface.co/apracv/kaveri-embedding-45m", 28, INK, weight=600))

    # 2. size against score
    s = slide(2, ["Strong for its size"], ["MTEB Indic Elo against active parameters.", "Up and to the left is better."],
              "Kaveri’s Elo is our own estimate from running all 20 tasks, usually within 56 points, not an official ranking. Active size leaves out the word table. "
              "Board of 26 December 2026, Elo above 800.")
    x0, x1, y0, y1 = 150, W - M, 1065, 345
    px = lambda v: x0 + (x1 - x0) * (math.log10(v) - math.log10(3e6)) / (math.log10(2e10) - math.log10(3e6))  # noqa: E731
    py = lambda v: y0 - (y0 - y1) * (v - 800) / 900  # noqa: E731
    for v in range(800, 1701, 200):
        s += line(x0, py(v), x1, py(v)) + (text(x0 - 16, py(v) + 9, f"{v:,}", 26, GREY, anchor="end") if v else "")
    for v, n in ((1e7, "10M"), (1e8, "100M"), (1e9, "1B"), (1e10, "10B")):
        s += text(px(v), y0 + 42, n, 26, GREY, anchor="middle")
    s += text((x0 + x1) / 2, y0 + 82, "Active parameters", 27, GREY, anchor="middle")
    sized = {k: v for k, v in active.items() if v[1] and v[0] > 800}
    assert not [k for k, v in sized.items() if v[1] <= size and v[0] >= elo]
    s += "".join(f'<circle cx="{px(v[1]):.1f}" cy="{py(v[0]):.1f}" r="8" fill="{DOT}" stroke="#fff" stroke-width="2"/>' for v in sized.values())
    for k, n, dx, dy, an in (("cidcodes/indic-e5-small", "Indic E5 Small", 18, -14, "start"), ("hotchpotch/bekko-embedding-v1-a8m", "bekko a8m", 0, 40, "middle"),
                             ("intfloat/multilingual-e5-large-instruct", "mE5 Large Instruct", -14, -18, "end"), ("bharatgenai/Param2-Embedding-1.4B", "Param2 1.4B", -16, -14, "end"),
                             ("ibm-granite/granite-embedding-107m-multilingual", "Granite 107M", 34, 38, "end")):
        x, y = px(active[k][1]), py(active[k][0])
        s += f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9" fill="{GREY}" stroke="#fff" stroke-width="2"/>' + text(x + dx, y + dy, n, 25, GREY, weight=600, anchor=an)
    x, y = px(size), py(elo)
    s += line(x, py(elo - 56), x, py(elo + 56), TEAL, 4) + f'<circle cx="{x:.1f}" cy="{y:.1f}" r="17" fill="{TEAL}" stroke="#fff" stroke-width="4"/>'
    pages.append(s + head(x - 28, y - 6, "Kaveri", 42, anchor="end") + text(x - 28, y + 28, f"about {round(elo / 5) * 5:,}", 27, GREY, anchor="end"))

    # 3. twenty tasks
    s = slide(3, ["All 20 MTEB Indic tasks"], ["Average score in each group, out of 100"],
              f"We ran the tasks ourselves. XQuAD, one of the two retrieval tasks, overlaps with Kaveri’s training data and lifts that average. "
              f"Middle is the median of {len(board)} ranked models, many not built for Indian languages.")
    s += rect(M, 325, 30, 22, TEAL, 5) + text(M + 44, 346, "Kaveri", 28) + line(M + 182, 320, M + 182, 352, INK, 5) + text(M + 200, 346, "Middle of the board", 28)
    for i, (k, v) in enumerate(zip(ORDER, mine)):
        y, mid, full = 398 + i * 110, float(np.median([b[3][i] for b in board])), W - 2 * M - 110
        n = len(groups[k])
        s += text(M, y + 14, ORDER[k], 32, weight=600) + text(W - M - 110, y + 14, f"{n} task{'s' * (n > 1)}", 26, GREY, anchor="end")
        s += rect(M, y + 30, full, 40, PALE, 6) + rect(M, y + 30, full * v / 100, 40, TEAL, 6) + line(M + full * mid / 100, y + 22, M + full * mid / 100, y + 78, INK, 5)
        s += head(W - M, y + 65, f"{v:.1f}", 42, anchor="end")
    pages.append(s)

    # 4. every language
    s = slide(4, ["Every language, scored"], ["Five tests, out of 100. Darker is higher."],
              "Belebele (nDCG@10), Dakshina (F1), IndicCrosslingualSTS (Spearman), MASSIVE and IndicSentiment (accuracy). Dash: not covered by the test.")
    cols = ["Search", "Typed", "Meaning", "Intent", "Sentiment"]
    left, cw, rh, top = M + 210, 145, 61, 395
    for j, c in enumerate(cols):
        s += text(left + j * cw + cw / 2, 372, c, 28, weight=600, anchor="middle")
    tint = lambda v: "#" + "".join(f"{round(a + (b - a) * max(0, min(1, (v - 10) / 85))):02x}" for a, b in zip((244, 250, 249), (110, 205, 194)))  # noqa: E731
    for i, (c, n) in enumerate(NAMES.items()):
        s += text(M, top + i * rh + 41, n, 31, weight=600)
        for j, t in enumerate(TASKS):
            v, x = ind[t].get(c), left + j * cw
            s += (rect(x + 2, top + i * rh + 2, cw - 4, rh - 4, tint(v), 8) if v is not None else "") + text(x + cw / 2, top + i * rh + 41, f"{v:.1f}" if v is not None else "–", 30, INK if v is not None else GREY, anchor="middle")
    pages.append(s)

    # 5. how it works
    def box(x, y, w, h, title, sub, edge, size, fonts="Baloo 2"):
        t = rect(x, y, w, h, "#fff", 24, edge) + text(x + w / 2, y + h / 2 + (size * .33 if not sub else -2), title, size, INK, fonts, 700, "middle")
        return t + (text(x + w / 2, y + h / 2 + 42, sub, 29, GREY, anchor="middle") if sub else "")
    flow = lambda d, c: f'<path d="{d}" stroke="{c}" stroke-width="20" fill="none" stroke-linecap="round"/>'  # noqa: E731
    s = slide(5, ["It reads the script,", "then picks a path"], ["We call it a script switch."], "Urdu is written in Arabic script, so it takes the gold path.")
    s += text(290, 455, "Indian scripts", 31, INK, weight=600, anchor="middle") + text(790, 455, "English letters and the rest", 31, INK, weight=600, anchor="middle")
    s += box(M, 480, 436, 150, "नदी  நதி  ನದಿ", "", TEAL, 60, "Baloo 2, Baloo Thambi 2, Baloo Tamma 2") + box(572, 480, 436, 150, "nadi  river", "", GOLD, 60)
    s += flow("M290 660 V715", TEAL) + flow("M790 660 V715", GOLD) + box(M, 745, 436, 160, "Main weights", "43.1M parameters", TEAL, 50) + box(572, 745, 436, 160, "Main + add-on", "2.2M more parameters", GOLD, 50)
    s += flow("M290 935 C290 1010 500 970 500 1035", TEAL) + flow("M790 935 C790 1010 580 970 580 1035", GOLD) + rect(270, 1065, 540, 150, NIGHT, 24)
    pages.append(s + head(540, 1137, "One shared space", 50, "#fff", "middle") + text(540, 1182, "384 numbers per text", 29, "#C9DCDC", anchor="middle"))

    # 6. try it
    s = slide(6, ["Try it in your language"], ["Free to use, MIT licence"], "Speed is the 8-bit version on an Apple Silicon Mac mini, using the CPU.")
    code = [("from sentence_transformers import SentenceTransformer", 0), ("", 0), ("model = SentenceTransformer(", 0), ('"apracv/kaveri-embedding-45m",', 1), ("trust_remote_code=True)", 1), ("", 0),
            ("q = model.encode(question,", 0), ('prompt_name="query")', 1), ("d = model.encode(passages,", 0), ('prompt_name="document")', 1), ("scores = model.similarity(q, d)", 0)]
    s += rect(M, 330, W - 2 * M, 545, NIGHT, 28) + "".join(text(M + 40 + 60 * k, 396 + i * 43, c, 27, "#EAF4F2", "Menlo", 400) for i, (c, k) in enumerate(code))
    for i, (a, b) in enumerate((("45.3M", "parameters in total"), ("47 MB", "8-bit download"), (f"{ms:.1f} ms", "per question"), ("512", "tokens, longest input"))):
        x, y = M + (i % 2) * 478, 905 + (i // 2) * 160
        s += rect(x, y, 458, 140, PALE, 24) + head(x + 32, y + 72, a, 58, TEAL if i in (0, 3) else GOLD) + text(x + 32, y + 114, b, 29, GREY)
    pages.append(s)

    for p in POST.glob("*.png"):
        p.unlink()
    svgs = []
    for i, (p, n) in enumerate(zip(pages, ("cover", "size-vs-score", "mteb-indic", "languages", "how-it-works", "try-it")), 1):
        save(POST / f"{i}-{n}.png", W, H, p, "#ffffff", 2)
        f = POST / f".{i}.svg"
        save(f, W, H, p, "#ffffff")
        svgs.append(f)
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(POST / "kaveri-carousel.pdf"), *map(str, svgs)], check=True)
    for f in svgs:
        f.unlink()

    s = mark(36, 36, 200, TEAL, GOLD, "s") + head(232, 176, "Kaveri", 124) + rows_of(78, 306, ["A small Indic embedding", "model for 13 Indian", "languages and English"], 42, 56, INK, weight=600)
    s += text(78, 546, f"~{place} of {len(board) + 1} on MTEB Indic (our estimate)", 28, GREY)
    for i, (w, f) in enumerate(WORDS):
        s += text(740 + (i % 3) * 176, 150 + (i // 3) * 130, w, 66, TEAL if i < 9 else GOLD, f, 700, "middle")
    save(OUT / "social.png", 1200, 630, s, "#ffffff", 2)
    print("elo", round(elo), "place", place, "groups", [round(v, 1) for v in mine], "medians", [round(float(np.median([b[3][i] for b in board])), 1) for i in range(7)], "dots", len(sized))


if __name__ == "__main__":
    main()
