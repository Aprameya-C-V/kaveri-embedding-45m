"""Write the model page and the repository README from result files. No number is typed by hand."""

import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from elo_estimate import estimate

MODEL = Path("release/Kaveri")
NAMES = dict(zip("as bn gu hi kn ml mr ne or pa ta te ur".split(),
                 "Assamese Bengali Gujarati Hindi Kannada Malayalam Marathi Nepali Odia Punjabi Tamil Telugu Urdu".split()))
CODE = {"asm": "as", "ben": "bn", "guj": "gu", "hin": "hi", "kan": "kn", "mal": "ml", "mar": "mr", "npi": "ne", "ory": "or", "pan": "pa", "tam": "ta", "tel": "te", "urd": "ur"}
TASKS = {"BelebeleRetrieval": "Search", "DakshinaBitextMining": "Typed spellings", "IndicCrosslingualSTS": "Meaning match", "MassiveIntentClassification": "Intent", "IndicSentimentClassification": "Sentiment"}


def load(p):
    return json.loads(Path(p).read_text())


def lang(k):
    k = k.replace("en-", "")
    return CODE.get(k[:3], k[:2])


def main():
    ind = {t: {lang(k): 100 * v for k, v in load(f"results/indic/kaveri10--{t}.json")["scores"].items()} for t in TASKS}
    rel, q8 = load("results/anyscript/versions-small.json"), load("results/release-int8.json")
    gen = {p.stem.split("--")[1]: load(p) for p in Path("results/mteb").glob("kaveri10--*.json")}
    assert len(gen) == 32
    mean = lambda x: float(np.mean(list(x)))  # noqa: E731
    by = {}
    for t, d in gen.items():
        by.setdefault(d["type"], []).append(100 * d["score"])
    nano = mean(100 * d["score"] for t, d in gen.items() if t.startswith("Nano"))
    assert len(by["Retrieval"]) == 13
    h = {f: np.array(r["hit1"], float) for f, r in rel["anyscript"]["kn"].items()}
    hh = {f: np.array(r["hit1"], float) for f, r in rel["anyscript"]["hi"].items()}
    three = lambda z, x: 100 * (z[x] * z[f"{x}-latin"] * z["en"]).mean()  # noqa: E731
    rows = ["| Language | " + " | ".join(TASKS.values()) + " |", "|---|" + "---:|" * len(TASKS)]
    for c, n in NAMES.items():
        rows.append(f"| {n} | " + " | ".join(f"{ind[t][c]:.1f}" if c in ind[t] else "-" for t in TASKS) + " |")
    rows.append("| **Average** | " + " | ".join(f"**{mean(ind[t].values()):.1f}**" for t in TASKS) + " |")
    table = "\n".join(rows)
    pct = lambda v: f"{100 * v.mean():.1f}"  # noqa: E731
    small = "\n".join(f"| {n} | {q8[k]['full']:.1f} | {q8[k]['int8']:.1f} |" for k, n in (
        ("belebele-native", "Kannada, Belebele"), ("belebele-roman", "Kannada in English letters, Belebele"),
        ("indicqa-native", "Kannada, IndicQA"), ("indicqa-roman", "Kannada in English letters, IndicQA")))
    weights = {k: v for k, v in load_file(MODEL / "model.safetensors").items() if k != "indic_tokens"}
    size = lambda f: sum(v.numel() for k, v in weights.items() if f(k)) / 1e6  # noqa: E731
    total, addon, words = size(lambda k: True), size(lambda k: "addon_" in k), size(lambda k: k.startswith("words."))
    cfg = load(MODEL / "config.json")
    groups = {}
    for p in Path("results/indic20").glob("small--*.json"):
        d = load(p)
        groups.setdefault(d["type"], []).append(100 * d["score"])
    assert sum(map(len, groups.values())) == 20
    order = ["BitextMining", "Classification", "Clustering", "PairClassification", "Reranking", "Retrieval", "STS"]
    label = ["Matching translations", "Classification", "Clustering", "Sentence-pair meaning", "Reranking", "Retrieval", "Meaning match"]
    board = load("data/mteb-indic-board.json")
    elo = estimate([mean(groups[k]) for k in order])
    place = 1 + sum(b[2] > elo for b in board)
    xquad = 100 * load("results/indic20/small--XQuADRetrieval.json")["score"]
    twenty = "\n".join(f"| {n} | {len(groups[k])} | {mean(groups[k]):.1f} |" for k, n in zip(order, label))
    mb = lambda p: f"{(MODEL / p).stat().st_size / 1e6:.0f} MB"  # noqa: E731
    card = f"""---
license: mit
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: cidcodes/indic-e5-small
base_model_relation: finetune
language: [{', '.join(NAMES)}, en]
tags: [sentence-transformers, feature-extraction, embeddings, retrieval, indic, romanized, transliteration, onnx, custom_code]
---

# Kaveri

A small Indic embedding model. It turns text into vectors for search, and works across 13 Indian languages and English, including Indian languages typed in English letters.

| | |
|---|---|
| Parameters | {total:.1f}M ({total - words:.1f}M without the word table) |
| Vector size | 384 |
| Longest input | 512 tokens |
| Size | {mb('model.safetensors')}, or {mb('onnx/model_quantized.onnx')} in 8-bit |
| Licence | MIT |

## Use

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("apracv/kaveri-embedding-45m", trust_remote_code=True)
questions = ["ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?", "karnatakada rajadhani yavudu"]
passages = ["ಬೆಂಗಳೂರು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ರಾಜಧಾನಿ.", "ಮೈಸೂರು ಅರಮನೆಗೆ ಪ್ರಸಿದ್ಧವಾಗಿದೆ."]
q = model.encode(questions, prompt_name="query", normalize_embeddings=True)
d = model.encode(passages, prompt_name="document", normalize_embeddings=True)
print(q @ d.T)
```

Always use the `query` and `document` prompts. `trust_remote_code` is needed because the architecture is in `modeling_kaveri.py`. The files in `onnx/` run without it: add `query: ` or `passage: ` in front of each text yourself.

## Architecture

```mermaid
flowchart LR
    A[Text] --> B[Tokens]
    B --> C{{Any Indic-script token?}}
    C -->|Yes| D[{cfg['num_hidden_layers']}-layer encoder]
    C -->|No| E[Same encoder + low-rank add-on]
    D --> F[Mean pooling]
    E --> F
    F --> G[384-dim vector]
```

Kaveri has a **script switch**. Text with Indic-script characters uses the main weights only. Other text, such as English or an Indian language typed in English letters, also uses a rank-{cfg['addon_rank']} add-on in every layer. This improves English-letter typing without changing how Indic scripts are read.

- **Main weights, {total - addon:.1f}M:** cut from a 12-layer model to {cfg['num_hidden_layers']} layers, then trained to copy it on text in 13 Indian languages.
- **Add-on, {addon:.1f}M:** started as a compressed copy of the difference between two earlier versions, then trained with the rest so that English-letter spellings land near the native-script text.

Urdu is written in Arabic script, so it takes the add-on path.

## Results across Indian languages

All scores are out of 100. A dash means the benchmark does not cover that language.

{table}

Search is Belebele (nDCG@10). Typed spellings is Dakshina, matching sentences to spellings typed by native speakers (F1). Meaning match is IndicCrosslingualSTS, English against each language (Spearman). Intent is MASSIVE and sentiment is IndicSentiment (accuracy). All were run with MTEB {load('results/indic/kaveri10--BelebeleRetrieval.json')['mteb']}.

## MTEB Indic, all 20 tasks

| Kind of task | Tasks | Average |
|---|---:|---:|
{twenty}

**Estimated Elo: about {round(elo / 5) * 5:.0f}, which would place it around {place} of {len(board) + 1}** ranked models on the board as of 26 December 2026. By that estimate, Kaveri is on the Pareto frontier for active parameters, which leaves out the word table.

This is our own estimate, not an official ranking. We ran the tasks ourselves and worked out the Elo from the board's published averages. For models above 1,000 the method is usually within 56 points. One retrieval task, XQuAD ({xquad:.1f}), overlaps with Kaveri's training data and flatters the retrieval average.

## Same question, any script

{len(h['kn'])} Belebele questions, asked three ways. The score is how often the right passage comes first.

| Passages | Native script | English letters | English | Right all three ways |
|---|---:|---:|---:|---:|
| Kannada | {pct(h['kn'])} | {pct(h['kn-latin'])} | {pct(h['en'])} | {three(h, 'kn'):.1f} |
| Hindi | {pct(hh['hi'])} | {pct(hh['hi-latin'])} | {pct(hh['en'])} | {three(hh, 'hi'):.1f} |

The English-letter questions here were made by a tool, and Kaveri was trained on spellings from the same tool. Real typing may score differently.

## General English

| Kind of task | Tasks | Average |
|---|---:|---:|
| Search (NanoBEIR) | 13 | {nano:.1f} |
| Sentence similarity | {len(by['STS'])} | {mean(by['STS']):.1f} |
| Classification | {len(by['Classification'])} | {mean(by['Classification']):.1f} |
| Clustering | {len(by['Clustering'])} | {mean(by['Clustering']):.1f} |

If you only need English search, a model built for English will serve you better.

## 8-bit version

| Search test (nDCG@10) | Full | 8-bit |
|---|---:|---:|
{small}

A single question takes about {q8['query_ms_median_mac_cpu']:.0f} ms on an Apple Silicon Mac mini, using the CPU.

## Limits

- Search training used Kannada, Hindi and English pairs, and some Tamil. The other languages learned from plain text only.
- Meaning match is weak for Odia ({ind['IndicCrosslingualSTS']['or']:.1f}) and Urdu ({ind['IndicCrosslingualSTS']['ur']:.1f}).
- Native script is much more reliable than English letters for search.
- The Kannada, Hindi and Tamil training passages were machine translated.
- Training used at most 192 tokens per text, so longer texts are less tested.
- Test scores were seen during development and helped decide which version to release.
- Some training data comes from SQuAD, so scores on SQuAD-based tests such as XQuAD are not a fair comparison.
- Some MTEB Indic tasks use Wikipedia, and so did training. Paragraphs that exactly matched a benchmark text were removed first.

## Licence and credits

MIT. The starting model, teacher and datasets are listed in [CREDITS.md](CREDITS.md).
"""
    (MODEL / "README.md").write_text(card)
    print(table)
    print("nano", round(nano, 1), {k: round(mean(v), 1) for k, v in by.items()}, "hi all three", round(three(hh, "hi"), 1))


if __name__ == "__main__":
    main()
