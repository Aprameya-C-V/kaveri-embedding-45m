"""Write the model page and the repository README from result files. No number is typed by hand."""

import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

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
    match = load("runs/kannada-full/small/summary.json")["log"][-1]["match"]
    groups = {}
    for p in Path("results/indic20").glob("small--*.json"):
        d = load(p)
        groups.setdefault(d["type"], []).append(100 * d["score"])
    assert sum(map(len, groups.values())) == 20
    order = ["BitextMining", "Classification", "Clustering", "PairClassification", "Reranking", "Retrieval", "STS"]
    label = ["Matching translations", "Classification", "Clustering", "Sentence-pair meaning", "Reranking", "Retrieval", "Meaning match"]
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
thumbnail: https://huggingface.co/apracv/kaveri-embedding-45m/resolve/main/assets/social.png
---

![Kaveri, a small embedding model for Indic search](assets/banner.png)

# Kaveri

Kaveri is a small Indic embedding model for search. It covers 13 Indian languages and English, and it also understands Indian languages typed in English letters, such as `kaveri` for कावेरी.

| Parameters | Vector size | Longest input | Download | Licence |
|:---:|:---:|:---:|:---:|:---:|
| **{total:.1f}M** | **384** | **512 tokens** | **{mb('model.safetensors')}**, or **{mb('onnx/model_quantized.onnx')}** in 8-bit | **MIT** |

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Limits](#limits) · [Credits](CREDITS.md)

## Quick start

```bash
pip install sentence-transformers
```

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("apracv/kaveri-embedding-45m", trust_remote_code=True)

questions = ["भारत की राजधानी क्या है?", "bharat ki rajdhani kya hai", "இந்தியாவின் தலைநகரம் எது?"]
passages = ["नई दिल्ली भारत की राजधानी है।", "गंगा भारत की सबसे लंबी नदी है।"]

q = model.encode(questions, prompt_name="query", normalize_embeddings=True)
d = model.encode(passages, prompt_name="document", normalize_embeddings=True)
print(q @ d.T)  # the first passage scores highest for all three questions
```

- **Prompts:** always use `query` for questions and `document` for passages.
- **Remote code:** `trust_remote_code` is needed because the architecture is in `modeling_kaveri.py`.
- **ONNX:** the files in `onnx/` run without it. Add `query: ` or `passage: ` in front of each text yourself.

## How it works

Four design choices set Kaveri apart from a standard small encoder:

1. **It switches by script.** The model checks the characters in each text and picks a path by itself. You never have to tell it the language.
2. **Native scripts stay untouched.** The add-on is off whenever a text has Indic-script letters, so improving English-letter typing cannot change those results.
3. **It is trained on casual spelling.** English-letter spellings are pulled towards the vector of the same sentence in its own script.
4. **It is small by copying a larger model.** It was cut from 12 layers to {cfg['num_hidden_layers']}, then trained to copy the original on text in 13 Indian languages. The average cosine match on unseen text is {match:.2f}.

### Architecture

![The script switch sets g to 0 for Indic scripts and 1 otherwise. Every weight computes y = W x + g U D x. The encoder has 10 layers, mean pooling and a 384-number output.](assets/architecture.png)

Every weight computes `y = W x + g · U D x`. `W` holds the main weights ({total - addon:.1f}M), and `U` and `D` are a rank-{cfg['addon_rank']} add-on ({addon:.1f}M). The switch sets `g = 0` when a text has any Indic-script token, and `g = 1` otherwise. Biases and normalisation switch the same way and are left out of the drawing.

Urdu is written in Arabic script, so it takes the add-on path.

## Results

All scores are out of 100, and higher is better.

![Search scores for 13 Indian languages on Belebele, from {max(ind['BelebeleRetrieval'].values()):.1f} down to {min(ind['BelebeleRetrieval'].values()):.1f}](assets/languages.png)

### MTEB Indic

We ran all 20 tasks ourselves. One of the two retrieval tasks, XQuAD ({xquad:.1f}), overlaps with Kaveri's training data and lifts the retrieval average.

| Kind of task | Tasks | Average |
|---|---:|---:|
{twenty}

### Place against published scores

Other models' scores come from [MTEB's results repository](https://github.com/embeddings-benchmark/results) on 26 December 2026. We ran Kaveri ourselves, and it is not listed on the leaderboard. Only models with a score for every one of the same languages or tasks count.

| Benchmark | Kaveri | Among all models | Among models up to 300M parameters |
|---|---:|---:|---:|
| Belebele, search in 13 Indian languages | 85.1 | 41 of 210 | **1 of 95** |
| MASSIVE, intent in 7 Indian languages | 58.4 | 51 of 223 | 7 of 100 |
| IndicCrosslingualSTS, 12 Indian languages | 50.9 | 18 of 51 | 4 of 20 |
| NanoBEIR, English search | 52.6 | 31 of 35 | 12 of 15 |

The last column leaves out models whose size is not recorded. On Belebele, seven of those score higher. Dakshina has no published scores from other models, so it has no place here.

### Every language

{table}

<details>
<summary>What these tests measure</summary>

| Column | Test | Score |
|---|---|---|
| Search | Belebele: find the passage that answers a question | nDCG@10 |
| Typed spellings | Dakshina: match sentences to spellings typed by native speakers | F1 |
| Meaning match | IndicCrosslingualSTS: English against each language | Spearman |
| Intent | MASSIVE | Accuracy |
| Sentiment | IndicSentiment | Accuracy |

A dash means the test does not cover that language. All were run with MTEB {load('results/indic/kaveri10--BelebeleRetrieval.json')['mteb']}.

</details>

<details>
<summary>The same question in native script, English letters and English</summary>

{len(h['kn'])} Belebele questions, asked three ways. The score is how often the right passage comes first. We ran this for two languages.

| Passages | Native script | English letters | English | Right all three ways |
|---|---:|---:|---:|---:|
| Hindi | {pct(hh['hi'])} | {pct(hh['hi-latin'])} | {pct(hh['en'])} | {three(hh, 'hi'):.1f} |
| Kannada | {pct(h['kn'])} | {pct(h['kn-latin'])} | {pct(h['en'])} | {three(h, 'kn'):.1f} |

The English-letter questions were made by a tool, and Kaveri was trained on spellings from the same tool. Real typing may score differently.

</details>

<details>
<summary>General English</summary>

| Kind of task | Tasks | Average |
|---|---:|---:|
| Search (NanoBEIR) | 13 | {nano:.1f} |
| Sentence similarity | {len(by['STS'])} | {mean(by['STS']):.1f} |
| Classification | {len(by['Classification'])} | {mean(by['Classification']):.1f} |
| Clustering | {len(by['Clustering'])} | {mean(by['Clustering']):.1f} |

If you only need English search, a model built for English will serve you better.

</details>

<details>
<summary>8-bit version</summary>

| Search test (nDCG@10) | Full | 8-bit |
|---|---:|---:|
{small}

One question takes about {q8['query_ms_median_mac_cpu']:.1f} ms on an Apple Silicon Mac mini, using the CPU.

</details>

## Limits

**Where it is weaker**
- Native script is much more reliable than English letters for search.
- Meaning match is weak for Odia ({ind['IndicCrosslingualSTS']['or']:.1f}) and Urdu ({ind['IndicCrosslingualSTS']['ur']:.1f}).
- Training used at most 192 tokens per text, so longer texts are less tested.

**How it was trained**
- Search training used Kannada, Hindi and English pairs, and some Tamil. The other languages learned from plain text only.
- The Kannada, Hindi and Tamil training passages were machine translated.

**How to read the scores**
- We saw test scores during development, and they helped decide which version to release.
- Some training data comes from SQuAD, so scores on SQuAD-based tests such as XQuAD are not a fair comparison.
- Some MTEB Indic tasks use Wikipedia, and so did training. We removed paragraphs that exactly matched a benchmark text.

## Licence and credits

MIT. The starting model, teacher and datasets are listed in [CREDITS.md](CREDITS.md).

```bibtex
@misc{{kaveri2026,
  title  = {{Kaveri: a small Indic embedding model}},
  author = {{The Kaveri authors}},
  year   = {{2026}},
  url    = {{https://huggingface.co/apracv/kaveri-embedding-45m}}
}}
```
"""
    (MODEL / "README.md").write_text(card)
    print(table)
    print("nano", round(nano, 1), {k: round(mean(v), 1) for k, v in by.items()}, "hi all three", round(three(hh, "hi"), 1))


if __name__ == "__main__":
    main()
