"""Draw the Kaveri logo, banner, page figures and LinkedIn images from the result files."""

import json
import subprocess
from pathlib import Path

from release_card import NAMES, lang

OUT = Path("release/Kaveri/assets")
POST = Path("release/linkedin")
NIGHT, PANEL, TEAL, GOLD, INK, SOFT = "#0B2B33", "#123A43", "#2BB3A8", "#F5A524", "#F1F7F6", "#A9C4C5"
# "river" in ten scripts, then in English letters and in English
WORDS = [("नदी", "Baloo 2"), ("নদী", "Baloo Da 2"), ("ਨਦੀ", "Baloo Paaji 2"), ("નદી", "Baloo Bhai 2"), ("ନଦୀ", "Baloo Bhaina 2"),
         ("நதி", "Baloo Thambi 2"), ("నది", "Baloo Tammudu 2"), ("ನದಿ", "Baloo Tamma 2"), ("നദി", "Baloo Chettan 2"),
         ("ندی", "Baloo Bhaijaan"), ("nadi", "Baloo 2"), ("river", "Baloo 2")]
A = "M160 92 V196 C160 292 366 256 366 420"
B = "M366 92 C366 256 160 220 160 316 V420"


def text(x, y, s, size, fill=INK, font="Avenir Next", weight=500, anchor="start"):
    s = s.replace("&", "&amp;").replace("<", "&lt;")
    font = ", ".join(f"'{f.strip()}'" for f in font.split(","))  # quoted, or "Baloo 2" is read as Baloo at size 2
    return f'<text x="{x}" y="{y}" font-family="{font}" font-weight="{weight}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{s}</text>'


def head(x, y, s, size, fill=INK, anchor="start"):
    return text(x, y, s, size, fill, "Baloo 2", 700, anchor)


def lines(x, y, rows, size, gap, **k):
    return "".join(text(x, y + i * gap, r, size, **k) for i, r in enumerate(rows))


def mark(x, y, size, one=TEAL, two=GOLD, name="m"):
    """The K: two streams crossing. The gap is a mask, so it works on any background."""
    return f'''<g transform="translate({x},{y}) scale({size / 512})"><mask id="{name}" maskUnits="userSpaceOnUse" x="0" y="0" width="512" height="512">
<rect width="512" height="512" fill="#fff"/><path d="{B}" stroke="#000" stroke-width="92" fill="none"/></mask>
<g mask="url(#{name})"><path d="{A}" stroke="{one}" stroke-width="64" stroke-linecap="round" fill="none"/></g>
<path d="{B}" stroke="{two}" stroke-width="64" stroke-linecap="round" fill="none"/></g>'''


def words(x, y, dx, dy, cols, size):
    out = ""
    for i, (w, f) in enumerate(WORDS):
        fill = GOLD if i >= 9 else TEAL  # Urdu, English letters and English take the add-on path
        out += text(x + (i % cols) * dx, y + (i // cols) * dy, w, size, fill, f, 700, "middle")
    return out


def save(path, w, h, body, bg=NIGHT, scale=1):
    path.parent.mkdir(parents=True, exist_ok=True)
    back = f'<rect width="{w}" height="{h}" fill="{bg}"/>' if bg else ""
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">{back}{body}</svg>\n'
    if path.suffix == ".svg":
        path.write_text(svg)
        return
    subprocess.run(["rsvg-convert", "-z", str(scale), "-o", str(path)], input=svg.encode(), check=True)


def bars(rows, x, y, w, step, thick, size):
    """One hue and a zero baseline. Rows run from high to low."""
    out, left = "", x + size * 6.2
    full = w - size * 6.2 - size * 2.6
    for i, (n, v) in enumerate(rows):
        top, end = y + i * step, left + full * v / 100
        out += text(left - size * .7, top + thick / 2 + size * .35, n, size, INK, anchor="end")
        out += f'<path d="M{left} {top} H{end - 6} q6 0 6 6 V{top + thick - 6} q0 6 -6 6 H{left} Z" fill="{TEAL}"/>'
        out += text(end + size * .5, top + thick / 2 + size * .35, f"{v:.1f}", size, SOFT, weight=600)
    return out + f'<path d="M{left} {y - 10} V{y + (len(rows) - 1) * step + thick + 10}" stroke="{SOFT}" stroke-width="2"/>'


def box(x, y, w, h, title, sub, edge, size):
    t = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="22" fill="{PANEL}" stroke="{edge}" stroke-width="4"/>'
    mid = y + h / 2
    t += head(x + w / 2, mid + (size * .3 if not sub else -size * .08), title, size, anchor="middle")
    return t + (text(x + w / 2, mid + size * .85, sub, size * .66, SOFT, anchor="middle") if sub else "")


def flow(d, color):
    return f'<path d="{d}" stroke="{color}" stroke-width="16" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'


def main():
    score = json.loads(Path("results/indic/kaveri10--BelebeleRetrieval.json").read_text())
    rows = sorted(((NAMES[lang(k)], 100 * v) for k, v in score["scores"].items()), key=lambda r: -r[1])
    assert len(rows) == 13

    ms = json.loads(Path("results/release-int8.json").read_text())["query_ms_median_mac_cpu"]

    save(OUT / "logo.svg", 512, 512, mark(0, 0, 512), None)
    save(OUT / "logo.png", 512, 512, mark(0, 0, 512), None, 2)
    save(OUT / "logo-tile.png", 512, 512, mark(26, 26, 460), NIGHT, 2)
    for name, ink in (("wordmark-dark", INK), ("wordmark-light", NIGHT)):
        save(OUT / f"{name}.png", 1180, 400, mark(-20, -10, 420, name="w") + head(385, 262, "Kaveri", 250, ink), None)

    save(OUT / "banner.png", 1600, 480, mark(46, 62, 250) + head(290, 232, "Kaveri", 150)
         + lines(98, 350, ["A small Indic embedding model", "for 13 Indian languages and English"], 36, 50, fill=SOFT)
         + words(960, 130, 172, 130, 4, 70), scale=2)
    save(OUT / "social.png", 1200, 630, mark(40, 40, 210) + head(245, 184, "Kaveri", 126)
         + lines(84, 318, ["A small Indic embedding", "model for 13 Indian", "languages and English"], 40, 54)
         + text(84, 548, "45.3M parameters  ·  MIT licence", 28, SOFT) + words(730, 150, 180, 130, 3, 68), scale=2)

    fig = box(50, 120, 330, 130, "नदी   நதி   ನದಿ", "", TEAL, 46).replace("'Baloo 2'", "'Baloo 2', 'Baloo Thambi 2', 'Baloo Tamma 2'") + box(50, 370, 330, 130, "nadi   river   ندی", "", GOLD, 46)
    fig += text(215, 92, "Has Indic-script letters", 27, SOFT, anchor="middle") + text(215, 542, "Everything else", 27, SOFT, anchor="middle")
    fig += flow("M398 185 H560", TEAL) + flow("M398 435 H560", GOLD)
    fig += box(580, 120, 420, 130, "Main weights", "43.1M parameters", TEAL, 42) + box(580, 370, 420, 130, "Main weights + add-on", "2.2M more", GOLD, 38)
    fig += flow("M1018 185 C1120 185 1090 290 1190 290", TEAL) + flow("M1018 435 C1120 435 1090 330 1190 330", GOLD)
    fig += box(1210, 235, 340, 150, "One vector", "384 numbers", INK, 44)
    save(OUT / "architecture.png", 1600, 600, fig, scale=2)
    save(OUT / "languages.png", 1600, 900, head(60, 96, "Search quality in 13 Indian languages", 52)
         + text(60, 142, "Belebele, nDCG@10, out of 100. Higher is better.", 28, SOFT) + bars(rows, 60, 190, 1480, 52, 30, 28), scale=2)

    foot = mark(66, 1222, 84, name="f") + head(150, 1284, "Kaveri", 50)
    save(POST / "1-cover.png", 1080, 1350, words(210, 190, 330, 172, 3, 112) + head(80, 900, "One word. Ten scripts.", 84) + head(80, 996, "One small model.", 84)
         + lines(80, 1078, ["Kaveri is a small Indic embedding model for search", "in 13 Indian languages and English."], 36, 50, fill=SOFT) + foot)
    p = head(80, 150, "It reads the script,", 80) + head(80, 240, "then picks a path", 80)
    p += box(80, 330, 430, 150, "नदी  நதி  ನದಿ", "", TEAL, 58).replace("'Baloo 2'", "'Baloo 2', 'Baloo Thambi 2', 'Baloo Tamma 2'") + box(570, 330, 430, 150, "nadi  river  ندی", "", GOLD, 58)
    p += text(295, 530, "Indian scripts", 32, SOFT, anchor="middle") + text(785, 530, "English letters, Urdu", 32, SOFT, anchor="middle")
    p += flow("M295 560 V620", TEAL) + flow("M785 560 V620", GOLD)
    p += box(80, 645, 430, 160, "Main weights", "43.1M parameters", TEAL, 50) + box(570, 645, 430, 160, "Main + add-on", "2.2M more", GOLD, 50)
    p += flow("M295 825 C295 900 505 860 505 925", TEAL) + flow("M785 825 C785 900 575 860 575 925", GOLD)
    p += box(290, 950, 500, 150, "One vector", "384 numbers", INK, 54)
    p += text(540, 1165, "So typing in English letters can find Indian-script text.", 34, SOFT, anchor="middle") + foot
    save(POST / "2-how-it-works.png", 1080, 1350, p)
    save(POST / "3-languages.png", 1080, 1350, head(80, 140, "13 Indian languages", 80)
         + lines(80, 200, ["How well it finds the right passage", "Belebele, nDCG@10, out of 100"], 32, 44, fill=SOFT) + bars(rows, 80, 290, 930, 68, 40, 34) + foot)
    facts = [("45.3M", "parameters in total"), ("47 MB", "in the 8-bit version"), (f"{ms:.1f} ms", "per question, 8-bit, Mac mini CPU"), ("MIT", "licence, weights included")]
    f = head(80, 150, "Small enough to", 80) + head(80, 240, "run on a laptop", 80)
    for i, (a, b) in enumerate(facts):
        f += head(80, 400 + i * 158, a, 104, GOLD if i % 2 else TEAL) + text(470, 390 + i * 158, b, 34)
    f += f'<rect x="80" y="985" width="920" height="170" rx="22" fill="{PANEL}"/>' + text(120, 1052, "On Hugging Face", 30, SOFT) + text(120, 1112, "apracv/kaveri-embedding-45m", 46, INK, weight=600)
    save(POST / "4-get-it.png", 1080, 1350, f + foot)


if __name__ == "__main__":
    main()
