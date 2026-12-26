"""Train a shared multilingual projection on local cached teacher embeddings."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from benchmark import ROOT, encoder, english, load, digest

RUN = Path("runs/indic-transfer")
LANGS = ("hi", "kn", "ta")
TEACHERS = ("Indic E5 Small", "EmbeddingGemma 2", "Kaveri")
CASES = ("native", "romanized")
SEED = 42


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def clean(text):
    return " ".join(text.split())


def language_data(lang, romanize):
    path = ROOT / f"{lang}.json"
    expected = load(Path("results/practical-bench/input-manifest.json"))["sha256"][
        path.name
    ]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    pools = {s: [] for s in ("train", "dev", "test")}
    used_docs, used_queries, used_romans = set(), set(), set()
    articles = load(path)["data"]

    def article_key(article):
        return digest("\n".join(clean(p["context"]) for p in article["paragraphs"]))

    for article in sorted(articles, key=article_key):
        group = article_key(article)
        bucket = int(group[:8], 16) % 10
        split = "train" if bucket < 6 else "dev" if bucket < 8 else "test"
        for passage in article["paragraphs"]:
            doc = clean(passage["context"])
            if doc.casefold() in used_docs:
                continue
            qa = sorted(passage["qas"], key=lambda q: digest(q["question"]))
            for item in qa:
                q = clean(item["question"])
                if not q or not any(a.get("text", "").strip() for a in item["answers"]):
                    continue
                r = clean(romanize(q)).lower()
                if (
                    not r
                    or r == q.lower()
                    or r in used_romans
                    or q.casefold() in used_queries
                ):
                    continue
                used_docs.add(doc.casefold())
                used_queries.add(q.casefold())
                used_romans.add(r)
                pools[split].append({"doc": doc, "q": q, "roman": r, "group": group})
                break
    return {
        s: sorted(v, key=lambda row: digest(row["q"]))[:n]
        for (s, v), n in zip(pools.items(), (240, 80, 80))
    }


def datasets():
    path = RUN / "data.json"
    if path.exists():
        return load(path)
    from uroman import Uroman

    romanize = Uroman().romanize_string
    all_data = {lang: language_data(lang, romanize) for lang in LANGS}
    docs, qs, indices, groups = english()
    rows = [
        {"doc": d, "q": q, "group": g}
        for d, q, g in zip(
            docs[: len(docs) - len(qs)],
            [
                r["q"]
                for r in map(
                    json.loads,
                    Path("runs/gpu-kit/data/train.jsonl").read_text().splitlines(),
                )
            ],
            [
                r["kind"]
                for r in map(
                    json.loads,
                    Path("runs/gpu-kit/data/train.jsonl").read_text().splitlines(),
                )
            ],
            strict=True,
        )
    ]
    ordered = sorted(rows, key=lambda r: digest(r["q"]))
    all_data["en"] = {
        "train": ordered[:720],
        "dev": ordered[720:880],
        "test": [
            {"doc": docs[i], "q": q, "group": g}
            for i, q, g in zip(indices, qs, groups, strict=True)
        ],
    }
    for lang, splits in all_data.items():
        assert min(map(len, splits.values())) >= 24, (
            lang,
            {s: len(v) for s, v in splits.items()},
        )
        for key in ("doc", "q", *(() if lang == "en" else ("group", "roman"))):
            groups = [{r[key] for r in rows} for rows in splits.values()]
            assert len(set.union(*groups)) == sum(map(len, groups)), (lang, key)
    write(path, all_data)
    return all_data


def cache_dir(name):
    folder = (
        "english-kaveri-reference"
        if name == "Kaveri"
        else name.lower().replace(" ", "-")
    )
    return RUN / folder


def cache(name, device, data):
    run = cache_dir(name)
    run.mkdir(exist_ok=True)
    pending = [
        lang
        for lang in data
        if (name != "Kaveri" or lang == "en") and not (run / f"{lang}.npz").exists()
    ]
    if not pending:
        return
    embed = encoder(name, device)
    for lang in pending:
        splits = data[lang]
        rows = splits["train"] + splits["dev"] + splits["test"]
        out = {
            "d": embed([r["doc"] for r in rows], False),
            "q": embed([r["q"] for r in rows], True),
        }
        if lang != "en":
            out["r"] = embed([r["roman"] for r in rows], True)
        for z in out.values():
            assert np.isfinite(z).all()
            z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-9)
        np.savez(run / f"{lang}.partial.npz", **out)
        (run / f"{lang}.partial.npz").replace(run / f"{lang}.npz")
        print("Cached", name, lang, len(rows), flush=True)


def read_cache(name, lang):
    f = cache_dir(name) / f"{lang}.npz"
    with np.load(f) as x:
        return {key: torch.from_numpy(x[key]) for key in x.files}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("cache", "fit"))
    p.add_argument("--device", default="mps", choices=("cpu", "mps"))
    args = p.parse_args()
    RUN.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    data = datasets()
    print(
        {lang: {s: len(v) for s, v in rows.items()} for lang, rows in data.items()},
        flush=True,
    )
    if args.stage == "cache":
        for name in TEACHERS:
            cache(name, args.device, data)
    else:
        from indic_fit import fit

        fit(data)


if __name__ == "__main__":
    main()
