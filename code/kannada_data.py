"""Build article-disjoint training data and separate Kannada test sets."""

import json
from pathlib import Path

import pandas as pd

from benchmark import digest, indic, load
from indic_transfer import clean, write

SRC = Path("data/indic-full")
RUN = Path("runs/kannada-full")
CAPS = {"kn": 9000, "hi": 1200, "ta": 1200}
DEV = {"kn": 400, "hi": 100, "ta": 100}


def english_rows(split):
    lines = Path(f"runs/gpu-kit/data/{split}.jsonl").read_text().splitlines()
    return [
        {"q": r["q"], "d": r["d"], "kind": r["kind"]} for r in map(json.loads, lines)
    ]


def squad_titles():
    by_id, by_doc = {}, {}
    for article in load(Path("data/sprint/squad.json"))["data"]:
        for p in article["paragraphs"]:
            by_doc[clean(p["context"])] = article["title"]
            for qa in p["qas"]:
                by_id[qa["id"]] = article["title"]
    return by_id, by_doc


def translated(lang, blocked, by_id, banned_text, romanize):
    seen_docs, seen_q, rows = set(), set(), []
    dropped = {"no_answer": 0, "unmapped": 0, "blocked_article": 0}
    raw = json.loads((SRC / f"squad-{lang}.json").read_text())
    for r in sorted(raw, key=lambda r: digest(r["id"])):
        if not any(a.strip() for a in r["answers"]["text"]):
            dropped["no_answer"] += 1
            continue
        # Kannada is the SQuAD train split, so its ids resolve to English articles.
        # Hindi and Tamil use the SQuAD dev split, which has different articles.
        title = by_id.get(r["id"])
        if lang == "kn" and title is None:
            dropped["unmapped"] += 1
            continue
        if title in blocked:
            dropped["blocked_article"] += 1
            continue
        d, q = clean(r["context"]), clean(r["question"])
        if len(q) < 8 or d in seen_docs or q in seen_q or d in banned_text or q in banned_text:
            continue
        seen_docs.add(d)
        seen_q.add(q)
        rows.append({"q": q, "d": d, "group": title or r["title"]})
    groups = sorted({r["group"] for r in rows}, key=digest)
    dev_groups, count = set(), 0
    for g in groups:
        if count >= DEV[lang]:
            break
        dev_groups.add(g)
        count += sum(r["group"] == g for r in rows)
    dev = [r for r in rows if r["group"] in dev_groups][: DEV[lang]]
    train = [r for r in rows if r["group"] not in dev_groups][: CAPS[lang]]
    for r in train + dev:
        r["roman"] = clean(romanize(r["q"])).lower()
    return train, dev, dropped


def tests():
    out = {}
    docs, ids, qs, gold = [], {}, [], []
    for line in (SRC / "belebele-kn.jsonl").read_text().splitlines():
        r = json.loads(line)
        d = clean(r["flores_passage"])
        if d not in ids:
            ids[d] = len(docs)
            docs.append(d)
        qs.append(clean(r["question"]))
        gold.append([ids[d]])
    out["belebele"] = {"docs": docs, "queries": qs, "gold": gold}

    frame = pd.read_parquet(SRC / "msmarco-kn.parquet")
    docs, ids, by_q = [], {}, {}
    for q, d in zip(frame["query"], frame["passage"], strict=True):
        q, d = clean(q), clean(d)
        if not q or not d:
            continue
        if d not in ids:
            ids[d] = len(docs)
            docs.append(d)
        by_q.setdefault(q, set()).add(ids[d])
    out["msmarco"] = {
        "docs": docs,
        "queries": list(by_q),
        "gold": [sorted(v) for v in by_q.values()],
    }

    c, q, rel = [
        pd.read_parquet(SRC / f"scidocs-kn-{k}.parquet")
        for k in ("corpus", "queries", "qrels")
    ]
    ids = {k: i for i, k in enumerate(c["_id"])}
    by_q = rel.groupby("query-id")["corpus-id"].apply(list).to_dict()
    out["scidocs"] = {
        "docs": [clean(t) for t in c["text"]],
        "queries": [clean(t) for t in q["text"]],
        "gold": [sorted(ids[d] for d in by_q[k]) for k in q["_id"]],
    }
    d, qs, idx, _ = indic("kn")
    out["indicqa"] = {"docs": d, "queries": qs, "gold": [[int(i)] for i in idx]}
    return out


def main():
    from uroman import Uroman

    RUN.mkdir(parents=True, exist_ok=True)
    romanize = Uroman().romanize_string
    by_id, by_doc = squad_titles()
    en = {s: english_rows(s) for s in ("train", "dev", "test")}
    blocked = {
        by_doc[clean(r["d"])]
        for s in ("dev", "test")
        for r in en[s]
        if r["kind"] == "passages"
    }
    test = tests()
    banned = {t for s in test.values() for k in ("docs", "queries") for t in s[k]}
    data = {"en": {"train": en["train"], "dev": en["dev"]}}
    audit = {"blocked_articles": len(blocked)}
    for lang in CAPS:
        train, dev, dropped = translated(lang, blocked, by_id, banned, romanize)
        data[lang] = {"train": train, "dev": dev}
        audit[lang] = dropped | {
            "train": len(train),
            "dev": len(dev),
            "train_articles": len({r["group"] for r in train}),
        }
        a, b = [{r["group"] for r in x} for x in (train, dev)]
        assert not a & b and not (a | b) & blocked
        for key in ("q", "d"):
            assert not {r[key] for r in train} & {r[key] for r in dev}
            assert not {r[key] for r in train + dev} & banned
    audit["tests"] = {
        k: {
            "queries": len(v["queries"]),
            "docs": len(v["docs"]),
            "gold_per_query": sum(map(len, v["gold"])) / len(v["gold"]),
        }
        for k, v in test.items()
    }
    write(RUN / "data.json", data)
    write(RUN / "tests.json", test)
    write(RUN / "audit.json", audit)
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
