# Kaveri

A small Indic embedding model. It turns text into vectors for search, and works across 13 Indian languages and English, including Indian languages typed in English letters.

| | |
|---|---|
| Parameters | 45.3M (19.1M without the word table) |
| Vector size | 384 |
| Longest input | 512 tokens |
| Size | 181 MB, or 47 MB in 8-bit |
| Licence | MIT |
| Weights | [apracv/kaveri-embedding-45m](https://huggingface.co/apracv/kaveri-embedding-45m) on Hugging Face |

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
    B --> C{Any Indic-script token?}
    C -->|Yes| D[10-layer encoder]
    C -->|No| E[Same encoder + low-rank add-on]
    D --> F[Mean pooling]
    E --> F
    F --> G[384-dim vector]
```

Kaveri has a **script switch**. Text with Indic-script characters uses the main weights only. Other text, such as English or an Indian language typed in English letters, also uses a rank-16 add-on in every layer. This improves English-letter typing without changing how Indic scripts are read.

- **Main weights, 43.1M:** cut from a 12-layer model to 10 layers, then trained to copy it on text in 13 Indian languages.
- **Add-on, 2.2M:** started as a compressed copy of the difference between two earlier versions, then trained with the rest so that English-letter spellings land near the native-script text.

Urdu is written in Arabic script, so it takes the add-on path.

## Results across Indian languages

All scores are out of 100. A dash means the benchmark does not cover that language.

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

Search is Belebele (nDCG@10). Typed spellings is Dakshina, matching sentences to spellings typed by native speakers (F1). Meaning match is IndicCrosslingualSTS, English against each language (Spearman). Intent is MASSIVE and sentiment is IndicSentiment (accuracy). All were run with MTEB 2.28.18.

## MTEB Indic, all 20 tasks

| Kind of task | Tasks | Average |
|---|---:|---:|
| Matching translations | 2 | 70.5 |
| Classification | 12 | 65.3 |
| Clustering | 1 | 34.6 |
| Sentence-pair meaning | 1 | 73.3 |
| Reranking | 1 | 84.0 |
| Retrieval | 2 | 85.2 |
| Meaning match | 1 | 50.9 |

**Estimated Elo: about 1235, which would place it around 21 of 138** ranked models on the board as of 26 December 2026. By that estimate, Kaveri is on the Pareto frontier for active parameters, which leaves out the word table.

This is our own estimate, not an official ranking. We ran the tasks ourselves and worked out the Elo from the board's published averages. For models above 1,000 the method is usually within 56 points. One retrieval task, XQuAD (93.6), overlaps with Kaveri's training data and flatters the retrieval average.

## Same question, any script

900 Belebele questions, asked three ways. The score is how often the right passage comes first.

| Passages | Native script | English letters | English | Right all three ways |
|---|---:|---:|---:|---:|
| Kannada | 75.3 | 48.9 | 78.6 | 44.8 |
| Hindi | 78.0 | 52.6 | 81.7 | 48.9 |

The English-letter questions here were made by a tool, and Kaveri was trained on spellings from the same tool. Real typing may score differently.

## General English

| Kind of task | Tasks | Average |
|---|---:|---:|
| Search (NanoBEIR) | 13 | 52.6 |
| Sentence similarity | 7 | 80.0 |
| Classification | 5 | 72.3 |
| Clustering | 3 | 53.3 |

If you only need English search, a model built for English will serve you better.

## 8-bit version

| Search test (nDCG@10) | Full | 8-bit |
|---|---:|---:|
| Kannada, Belebele | 84.2 | 83.6 |
| Kannada in English letters, Belebele | 60.5 | 59.3 |
| Kannada, IndicQA | 78.7 | 78.9 |
| Kannada in English letters, IndicQA | 66.6 | 65.3 |

A single question takes about 2 ms on an Apple Silicon Mac mini, using the CPU.

## Limits

- Search training used Kannada, Hindi and English pairs, and some Tamil. The other languages learned from plain text only.
- Meaning match is weak for Odia (15.5) and Urdu (21.2).
- Native script is much more reliable than English letters for search.
- The Kannada, Hindi and Tamil training passages were machine translated.
- Training used at most 192 tokens per text, so longer texts are less tested.
- Test scores were seen during development and helped decide which version to release.
- Some training data comes from SQuAD, so scores on SQuAD-based tests such as XQuAD are not a fair comparison.
- Some MTEB Indic tasks use Wikipedia, and so did training. Paragraphs that exactly matched a benchmark text were removed first.

## What is in this repository

| Path | What it holds |
|---|---|
| `model/` | Architecture code, configuration and tokenizer. The weights are on Hugging Face |
| `code/` | Data preparation, training, export and benchmark scripts |
| `results/` | Raw benchmark scores behind the tables above |

The scripts are the ones we used, shared for reference. They expect the datasets listed in [CREDITS.md](CREDITS.md) and earlier checkpoints that are not included, so they will not run as they are.

## Licence and credits

MIT. The starting model, teacher and datasets are listed in [CREDITS.md](CREDITS.md).
