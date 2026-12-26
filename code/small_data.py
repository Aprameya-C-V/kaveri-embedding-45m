"""Clean Wikipedia text in 13 languages for copying the full model. Benchmark texts are removed."""

import json
import random
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import pyarrow.parquet as pq

from casual import casual
from indic_tasks import OUT as TASKS, digest

LANGS = "as bn gu hi kn ml mr ne or pa ta te ur".split()
OUT = Path("data/small")
PASSAGES, SENTENCES, ROMAN, HELD = 10000, 8000, 5000, 200


def build(lang):
    from uroman import Uroman

    rng, rom = random.Random(f"small-{lang}"), Uroman().romanize_string
    banned = set()
    for p in TASKS.glob("*.json"):
        banned |= set(json.loads(p.read_text()))
    text = pq.read_table(f"data/wiki/{lang}.parquet", columns=["text"])["text"].to_pylist()
    rng.shuffle(text)
    passages, sentences, seen, removed = [], [], set(), 0
    for doc in text:
        for para in doc.split("\n"):
            para = re.sub(r"\s+", " ", para).strip()
            if not 40 <= len(para) <= 2000 or para in seen:
                continue
            seen.add(para)
            parts = [s.strip() for s in re.split(r"(?<=[।॥.?!۔])\s+", para)]
            if digest(para) in banned or any(digest(s) in banned for s in parts if len(s) >= 20):
                removed += 1
                continue
            if len(para) >= 120 and len(passages) < PASSAGES + HELD:
                passages.append(para[:700])
            elif len(sentences) < SENTENCES + ROMAN + HELD:
                good = [s for s in parts if 20 <= len(s) <= 200]
                if good:
                    sentences.append(rng.choice(good))
        if len(passages) >= PASSAGES + HELD and len(sentences) >= SENTENCES + ROMAN + HELD:
            break
    held = passages[:HELD] + sentences[:HELD]
    passages, sentences = passages[HELD:], sentences[HELD:]
    roman = [[s, casual(rom(s).lower(), rng, lang == "hi")] for s in sentences[:ROMAN]]
    out = {"passages": passages, "sentences": sentences, "roman": roman, "held": held}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{lang}.json").write_text(json.dumps(out, ensure_ascii=False))
    return lang, {k: len(v) for k, v in out.items()}, "removed as test text", removed


if __name__ == "__main__":
    need = int(sys.argv[1])
    assert len(list(TASKS.glob("*.json"))) == need, "benchmark texts are not all loaded"
    with Pool(5) as pool:
        for r in pool.imap_unordered(build, LANGS):
            print("DATA", *r, flush=True)
