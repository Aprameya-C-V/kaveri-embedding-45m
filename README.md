![Kaveri, a small embedding model for Indic search](assets/banner.png)

# Kaveri

Kaveri is a small Indic embedding model for search. It covers 13 Indian languages and English, and it also understands Indian languages typed in English letters, such as `kaveri` for कावेरी.

| Parameters | Vector size | Longest input | Download | Licence |
|:---:|:---:|:---:|:---:|:---:|
| **45.3M** | **384** | **512 tokens** | **181 MB**, or **47 MB** in 8-bit | **MIT** |

[Weights on Hugging Face](https://huggingface.co/apracv/kaveri-embedding-45m) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Limits](#limits) · [Credits](CREDITS.md)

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
4. **It is small by copying a larger model.** It was cut from 12 layers to 10, then trained to copy the original on text in 13 Indian languages. The average cosine match on unseen text is 0.99.

### Architecture

![The script switch sets g to 0 for Indic scripts and 1 otherwise. Every weight computes y = W x + g U D x. The encoder has 10 layers, mean pooling and a 384-number output.](assets/architecture.png)

Every weight computes `y = W x + g · U D x`. `W` holds the main weights (43.1M), and `U` and `D` are a rank-16 add-on (2.2M). The switch sets `g = 0` when a text has any Indic-script token, and `g = 1` otherwise. Biases and normalisation switch the same way and are left out of the drawing.

Urdu is written in Arabic script, so it takes the add-on path.

## Results

All scores are out of 100, and higher is better.

![Search scores for 13 Indian languages on Belebele, from 88.9 down to 77.3](assets/languages.png)

### MTEB Indic

We ran all 20 tasks ourselves. One of the two retrieval tasks, XQuAD (93.6), overlaps with Kaveri's training data and lifts the retrieval average.

| Kind of task | Tasks | Average |
|---|---:|---:|
| Matching translations | 2 | 70.5 |
| Classification | 12 | 65.3 |
| Clustering | 1 | 34.6 |
| Sentence-pair meaning | 1 | 73.3 |
| Reranking | 1 | 84.0 |
| Retrieval | 2 | 85.2 |
| Meaning match | 1 | 50.9 |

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

| Language | Search | Typed spellings | Meaning match | Intent | Sentiment |
|---|---:|---:|---:|---:|---:|
| Assamese | 77.3 | - | 48.7 | - | 78.9 |
| Bengali | 88.0 | 88.9 | 57.5 | 57.8 | 80.7 |
| Gujarati | 80.7 | 95.3 | 61.0 | - | 82.5 |
| Hindi | 86.2 | 95.1 | 69.6 | 60.9 | 83.2 |
| Kannada | 84.9 | 93.3 | 62.1 | 56.8 | 80.9 |
| Malayalam | 88.9 | 87.3 | 62.1 | 61.7 | 82.4 |
| Marathi | 88.9 | 91.8 | 55.8 | - | 81.8 |
| Nepali | 85.7 | - | - | - | - |
| Odia | 85.7 | - | 15.5 | - | 79.5 |
| Punjabi | 81.5 | 91.7 | 57.1 | - | 81.5 |
| Tamil | 87.2 | 77.4 | 51.4 | 56.2 | 81.0 |
| Telugu | 84.5 | 85.4 | 48.4 | 57.2 | 81.1 |
| Urdu | 87.1 | 83.6 | 21.2 | 58.1 | 82.4 |
| **Average** | **85.1** | **89.0** | **50.9** | **58.4** | **81.3** |

<details>
<summary>What these tests measure</summary>

| Column | Test | Score |
|---|---|---|
| Search | Belebele: find the passage that answers a question | nDCG@10 |
| Typed spellings | Dakshina: match sentences to spellings typed by native speakers | F1 |
| Meaning match | IndicCrosslingualSTS: English against each language | Spearman |
| Intent | MASSIVE | Accuracy |
| Sentiment | IndicSentiment | Accuracy |

A dash means the test does not cover that language. All were run with MTEB 2.28.18.

</details>

<details>
<summary>The same question in native script, English letters and English</summary>

900 Belebele questions, asked three ways. The score is how often the right passage comes first. We ran this for two languages.

| Passages | Native script | English letters | English | Right all three ways |
|---|---:|---:|---:|---:|
| Hindi | 78.0 | 52.6 | 81.7 | 48.9 |
| Kannada | 75.3 | 48.9 | 78.6 | 44.8 |

The English-letter questions were made by a tool, and Kaveri was trained on spellings from the same tool. Real typing may score differently.

</details>

<details>
<summary>General English</summary>

| Kind of task | Tasks | Average |
|---|---:|---:|
| Search (NanoBEIR) | 13 | 52.6 |
| Sentence similarity | 7 | 80.0 |
| Classification | 5 | 72.3 |
| Clustering | 3 | 53.3 |

If you only need English search, a model built for English will serve you better.

</details>

<details>
<summary>8-bit version</summary>

| Search test (nDCG@10) | Full | 8-bit |
|---|---:|---:|
| Kannada, Belebele | 84.2 | 83.6 |
| Kannada in English letters, Belebele | 60.5 | 59.3 |
| Kannada, IndicQA | 78.7 | 78.9 |
| Kannada in English letters, IndicQA | 66.6 | 65.3 |

One question takes about 2.4 ms on an Apple Silicon Mac mini, using the CPU.

</details>

## Limits

**Where it is weaker**
- Native script is much more reliable than English letters for search.
- Meaning match is weak for Odia (15.5) and Urdu (21.2).
- Training used at most 192 tokens per text, so longer texts are less tested.

**How it was trained**
- Search training used Kannada, Hindi and English pairs, and some Tamil. The other languages learned from plain text only.
- The Kannada, Hindi and Tamil training passages were machine translated.

**How to read the scores**
- We saw test scores during development, and they helped decide which version to release.
- Some training data comes from SQuAD, so scores on SQuAD-based tests such as XQuAD are not a fair comparison.
- Some MTEB Indic tasks use Wikipedia, and so did training. We removed paragraphs that exactly matched a benchmark text.

## What is in this repository

| Path | What it holds |
|---|---|
| `model/` | Architecture code, configuration and tokenizer. The weights are on Hugging Face |
| `code/` | Data preparation, training, export and benchmark scripts |
| `results/` | Raw benchmark scores behind the tables above |
| `assets/` | Logo, banner and figures |

The scripts are the ones we used, shared for reference. They expect the datasets listed in [CREDITS.md](CREDITS.md) and earlier checkpoints that are not included, so they will not run as they are.

## Licence and credits

MIT. The starting model, teacher and datasets are listed in [CREDITS.md](CREDITS.md).

```bibtex
@misc{kaveri2026,
  title  = {Kaveri: a small Indic embedding model},
  author = {The Kaveri authors},
  year   = {2026},
  url    = {https://huggingface.co/apracv/kaveri-embedding-45m}
}
```
