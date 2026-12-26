"""Six public benchmarks on Kannada, Hindi and (for MASSIVE) English."""

import json
import sys
import time
import warnings
from pathlib import Path

import mteb
import torch
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from sentence_transformers import SentenceTransformer

import mteb_run
from benchmark import MODELS

warnings.filterwarnings("ignore")
OUT = Path("results/trio")
TASKS = {
    "IndicCrosslingualSTS": ["en-kn", "en-hi"],
    "DakshinaBitextMining": ["kan_Knda-kan_Latn", "hin_Deva-hin_Latn"],
    "MassiveIntentClassification": ["kn", "hi", "en"],
    "IN22GenBitextMining": ["eng_Latn-kan_Knda", "eng_Latn-hin_Deva", "hin_Deva-kan_Knda"],
    "SIB200Classification.v3": ["kan_Knda", "hin_Deva", "eng_Latn"],
    "IndicSentimentClassification": ["kn", "hi"],
}
# These compare like with like, so E5 models use the query prefix on every text.
E5 = mteb_run.E5 | {"BitextMining": "query: "}

PLAIN = {"altslate-indic": "AltSlate Indic", "vyakyarth": "Krutrim Vyakyarth"}  # no prompts


def get(name):
    if name in ("embeddinggemma-2", "qwen3-0.6b"):
        return mteb_run.get(name)
    if name in PLAIN:
        path, query, doc = MODELS[PLAIN[name]]
        path = Path(path.read_text().strip())
        prompts = {k: query for k in E5} | {"document": doc} if query else None
    elif name == "indic-e5-small":
        path = Path(Path("data/practical-bench/indic-e5-small.path").read_text().strip())
        prompts = E5
    else:
        path, prompts = Path(name), E5
    m = SentenceTransformer(str(path), device="cuda", local_files_only=True, trust_remote_code=name.startswith("release/"))
    m.max_seq_length = min(m.tokenizer.model_max_length, 512) if name in PLAIN else 512
    print(name, "prompts", prompts, "max tokens", m.max_seq_length, flush=True)
    return SentenceTransformerEncoderWrapper(m, model_prompts=prompts), path.name


def main():
    label = lambda n: Path(n).parent.name if "/" in n else n  # noqa: E731
    names, only = sys.argv[1].split(","), sys.argv[2:] or list(TASKS)
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name in names:
        model, revision = get(name)
        for t in only:
            dest = OUT / f"{label(name)}--{t}.json"
            if dest.exists():
                continue
            start = time.time()
            try:
                task = mteb.get_task(t, hf_subsets=TASKS[t], eval_splits=["test"])
                r = mteb.evaluate(model, task, cache=None, show_progress_bar=False,
                                  encode_kwargs={"batch_size": 16 if name in mteb_run.LARGE else 64}).task_results[0]
                scores = {x["hf_subset"]: x["main_score"] for x in r.scores["test"]}
                assert set(scores) == set(TASKS[t]), scores
            except Exception as e:  # recorded and reported, never averaged silently
                bad += 1
                print("FAILED", name, t, repr(e)[:400], flush=True)
                torch.cuda.empty_cache()
                continue
            dest.write_text(json.dumps({"model": label(name), "revision": revision, "task": t,
                "metric": task.metadata.main_score, "scores": scores, "mteb": mteb.__version__,
                "seconds": time.time() - start}, indent=1) + "\n")
            print(label(name), t, {k: round(100 * v, 2) for k, v in scores.items()}, f"{time.time() - start:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
