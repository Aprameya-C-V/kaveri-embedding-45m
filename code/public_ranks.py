"""Rank Kaveri against scores other models published in embeddings-benchmark/results.

Only models with every one of Kaveri's languages count. Each data version is listed apart, because
scores can move between versions. A model with several entries keeps its best score, which can only
lower Kaveri's place. Sizes come from MTEB's own model records."""
import glob
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT, SIZES = Path(sys.argv[1]), json.load(open(sys.argv[2]))
TASKS = ("BelebeleRetrieval", "IndicCrosslingualSTS", "MassiveIntentClassification", "IndicSentimentClassification")
official = {Path(f).stem: json.load(open(f)) for f in glob.glob("results/official/**/*.json", recursive=True) if "model_meta" not in f}


def published(task, langs, split="test"):
    out = defaultdict(dict)
    for f in ROOT.glob(f"*/*/{task}.json"):
        d = json.load(open(f))
        s = {x["hf_subset"]: x["main_score"] for x in d["scores"].get(split, [])} if "scores" in d else {}
        if set(langs) <= set(s) and "kaveri" not in f.parts[-3]:
            v, m = out[d["dataset_revision"][:8]], f.parts[-3]
            v[m] = max(v.get(m, 0), st.mean(s[x] for x in langs))
    return out


def show(name, mine, b):
    line = f"{name}: {100 * mine:.1f} -> {1 + sum(v > mine for v in b.values())} of {len(b) + 1}"
    for cap in (50e6, 100e6, 120e6, 300e6):
        s = {m: v for m, v in b.items() if (SIZES.get(m) or [None])[0] and SIZES[m][0] <= cap}
        line += f" | <={cap / 1e6:.0f}M: {1 + sum(v > mine for v in s.values())} of {len(s) + 1}"
    print(line, "| size unknown and higher:", sum(v > mine and not (SIZES.get(m) or [None])[0] for m, v in b.items()))
    small = sorted(((round(100 * v, 1), m.split("__")[-1], round(SIZES[m][0] / 1e6)) for m, v in b.items() if (SIZES.get(m) or [None])[0] and SIZES[m][0] <= 120e6), reverse=True)
    print("    small:", small[:7])


if __name__ == "__main__":
    for t in TASKS:
        s = json.load(open(f"results/indic/kaveri10--{t}.json"))["scores"]
        if t in official:
            o = {x["hf_subset"]: x["main_score"] for x in official[t]["scores"]["test"]}
            s = {k: o[k] for k in s}
        p, mine = published(t, s), st.mean(s.values())
        for r, b in p.items():
            show(f"{t} data {r}{' (ours)' if t in official and official[t]['dataset_revision'].startswith(r) else ''}", mine, b)
        merged = {}
        for b in p.values():
            for m, v in b.items():
                merged[m] = max(v, merged.get(m, 0))
        show(f"{t} all versions", mine, merged)
    nano, per, mine = [n for n in official if n.startswith("Nano")], defaultdict(list), []
    for n in nano:
        split = next(iter(official[n]["scores"]))
        mine.append(official[n]["scores"][split][0]["main_score"])
        for m, v in published(n, ["default"], split).get(official[n]["dataset_revision"][:8], {}).items():
            per[m].append(v)
    show(f"NanoBEIR {len(nano)} tasks", st.mean(mine), {m: st.mean(v) for m, v in per.items() if len(v) == len(nano)})
