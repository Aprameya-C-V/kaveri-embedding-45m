"""Score models on four untouched Kannada sets, romanized queries and English."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import benchmark
from benchmark import MODELS, encoder, english, load
from indic_transfer import clean, write
from kannada_data import RUN

DEVICE = "cuda" if torch.cuda.is_available() else "mps"

OUT = Path("results/kannada-bench")
RIVALS = [m for m in MODELS]


def test_sets():
    cache = RUN / "tests-roman.json"
    tests = load(RUN / "tests.json")
    if not cache.exists():
        from uroman import Uroman

        rom = Uroman().romanize_string
        write(cache, {k: [clean(rom(q)).lower() for q in v["queries"]] for k, v in tests.items()})
    roman = load(cache)
    docs, qs, idx, kinds = english()
    tests["english"] = {
        "docs": docs, "queries": qs, "gold": [[int(i)] for i in idx], "kinds": kinds,
    }
    return tests, roman


def per_query(q, d, gold):
    order = np.argsort(-(q @ d.T), axis=1, kind="stable")[:, :10]
    disc = 1 / np.log2(np.arange(2, 12))
    rows = {"hit1": [], "hit3": [], "ndcg10": []}
    for top, g in zip(order, gold, strict=True):
        hit = np.isin(top, g)
        rows["hit1"].append(float(hit[0]))
        rows["hit3"].append(float(hit[:3].any()))
        rows["ndcg10"].append(float((hit * disc).sum() / disc[: len(g)].sum()))
    return rows


def run(label, encode, tests, roman):
    OUT.mkdir(parents=True, exist_ok=True)
    for name, t in tests.items():
        dest = OUT / f"{label}-{name}.json"
        if dest.exists():
            continue
        def unit(texts, is_query):
            z = encode(texts, is_query)
            assert np.isfinite(z).all(), (label, name)
            return z / np.linalg.norm(z, axis=1, keepdims=True).clip(1e-9)

        d = unit(t["docs"], False)
        res = {"native": per_query(unit(t["queries"], True), d, t["gold"])}
        if name in roman:
            res["roman"] = per_query(unit(roman[name], True), d, t["gold"])
        if "kinds" in t:
            res["kinds"] = t["kinds"]
        write(dest, res)
        print(label, name, {v: {m: round(float(np.mean(x)), 4) for m, x in res[v].items()} for v in ("native", "roman") if v in res}, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="rival names, 'rivals', or run folders")
    a = p.parse_args()
    tests, roman = test_sets()
    names = [m for x in a.models for m in (RIVALS if x == "rivals" else [x])]
    for name in names:
        if name in MODELS:
            label = "English Kaveri" if name == "Kaveri" else name
        else:
            label = name
            MODELS[name] = (RUN / name / "Kaveri", "query: ", "passage: ")
        label = label.lower().replace(" ", "-")
        if all((OUT / f"{label}-{t}.json").exists() for t in tests):
            continue
        run(label, encoder(name, DEVICE), tests, roman)


if __name__ == "__main__":
    main()
