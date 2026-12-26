"""Ask the same question in several scripts and check whether the answer stays the same."""

import json
import sys
from pathlib import Path

import numpy as np

from benchmark import MODELS, encoder, load
from indic_transfer import clean, write
from kannada_bench import DEVICE, per_query
from kannada_data import RUN, SRC

OUT = Path("results/anyscript")
FORMS = ("kn", "kn-latin", "en", "hi", "hi-latin")
NAMES = {
    "labels-42": "Kaveri", "EmbeddingGemma 2": "EmbeddingGemma 2", "Indic E5 Small": "Indic E5 Small (base)",
    "AltSlate Indic": "AltSlate Indic", "Qwen3 0.6B": "Qwen3 0.6B",
}


def build():
    from uroman import Uroman

    rom = Uroman().romanize_string
    raw = {}
    for lang in ("kn", "hi", "en"):
        lines = (SRC / f"belebele-{lang}.jsonl").read_text().splitlines()
        raw[lang] = {(r["link"], clean(str(r["question_number"]))): r for r in map(json.loads, lines)}
        assert len(raw[lang]) == len(lines) == 900
    keys = sorted(raw["kn"])
    assert all(sorted(raw[x]) == keys for x in raw)
    # A passage is identified by its English text, so every language shares one numbering.
    ids, gold, docs = {}, [], {x: [] for x in raw}
    for k in keys:
        p = clean(raw["en"][k]["flores_passage"])
        if p not in ids:
            ids[p] = len(ids)
            for x in raw:
                docs[x].append(clean(raw[x][k]["flores_passage"]))
        i = ids[p]
        assert all(docs[x][i] == clean(raw[x][k]["flores_passage"]) for x in raw), k
        gold.append(i)
    q = {x: [clean(raw[x][k]["question"]) for k in keys] for x in raw}
    for x in ("kn", "hi"):
        q[f"{x}-latin"] = [clean(rom(t)).lower() for t in q[x]]
    write(RUN / "anyscript.json", {"docs": docs, "queries": q, "gold": gold})
    print("questions", len(gold), "passages", len(ids))
    for f in FORMS:
        print(f, "|", q[f][100])


def score(name):
    data = load(RUN / "anyscript.json")
    if name == "labels-42":
        MODELS[name] = (RUN / name / "Kaveri", "query: ", "passage: ")
    enc = encoder(name, DEVICE)

    def unit(texts, query):
        z = enc(texts, query)
        assert np.isfinite(z).all()
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    q = {f: unit(data["queries"][f], True) for f in FORMS}
    res = {}
    for corpus in ("kn", "en"):
        d = unit(data["docs"][corpus], False)
        res[corpus] = {}
        for f in FORMS:
            r = per_query(q[f], d, [[g] for g in data["gold"]])
            r["top1"] = (q[f] @ d.T).argmax(1).tolist()
            res[corpus][f] = r
    write(OUT / f"{name.lower().replace(' ', '-')}.json", res)
    print(name, {c: {f: round(100 * float(np.mean(v["hit1"])), 1) for f, v in x.items()} for c, x in res.items()}, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "build":
        build()
    else:
        for m in NAMES:
            score(m)
