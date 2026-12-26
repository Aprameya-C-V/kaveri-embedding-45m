"""Run a compact, general English MTEB set with each model's own prompts."""

import json
import sys
import time
import warnings
from pathlib import Path

import mteb
import torch
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from sentence_transformers import SentenceTransformer

warnings.filterwarnings("ignore")
OUT = Path("results/mteb")
LIGHT = """BIOSSES SICK-R STS12 STS13 STS14 STS15 STSBenchmark
Banking77Classification AmazonCounterfactualClassification MTOPDomainClassification
ToxicConversationsClassification TweetSentimentExtractionClassification
ArXivHierarchicalClusteringP2P ArXivHierarchicalClusteringS2S StackExchangeClustering.v2
AskUbuntuDupQuestions TwitterSemEval2015 TwitterURLCorpus SprintDuplicateQuestions""".split()
SYMMETRIC = ("STS", "Classification", "Clustering", "PairClassification")
# E5 convention: symmetric tasks use the query prefix on both sides.
E5 = {"query": "query: ", "document": "passage: "} | dict.fromkeys(SYMMETRIC, "query: ")
CAP = 512  # shared upper limit on tokens per text
LARGE = ("embeddinggemma-2", "qwen3-0.6b")
LOCAL = {
    "kaveri": ("runs/kannada-full/labels-42/Kaveri", E5, 512),
    "kaveri-final": ("release/Kaveri", E5, 512),
    "kaveri10": ("release/Kaveri10", E5, 512),
    "english-kaveri": ("runs/gpu-handoff/trained/exported/Kaveri", None, 256),
}
HUB = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
    "embeddinggemma-2": "google/embeddinggemma-2",
    "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
}


def get(name):
    if name in LOCAL:
        path, prompts, length = LOCAL[name]
        m = SentenceTransformer(path, device="cuda", local_files_only=True, trust_remote_code=name in ("kaveri-final", "kaveri10"))
        m.max_seq_length = length
        return SentenceTransformerEncoderWrapper(m, model_prompts=prompts), "local"
    if name == "embeddinggemma-2":
        # Text only. MTEB's loader needs video packages, so use the checkpoint's own prompts.
        path = Path("data/google.path").read_text().strip()
        m = SentenceTransformer(
            path, device="cuda", local_files_only=True,
            model_kwargs={"dtype": torch.bfloat16},
            config_kwargs={"vision_config": None, "audio_config": None},
        )
        m.max_seq_length = CAP
        return SentenceTransformerEncoderWrapper(m), Path(path).name
    meta = mteb.get_model_meta(HUB[name])
    extra = {"model_kwargs": {"dtype": torch.bfloat16}} if name in LARGE else {}
    model = mteb.get_model(HUB[name], device="cuda", **extra)
    inner = model.model
    inner.max_seq_length = min(inner.max_seq_length or CAP, CAP)
    print(name, "dtype", next(inner.parameters()).dtype, "max tokens", inner.max_seq_length, flush=True)
    return model, meta.revision


def main():
    names, only = sys.argv[1].split(","), sys.argv[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    nano = [t.metadata.name for t in mteb.get_benchmark("NanoBEIR").tasks]
    wanted = only or LIGHT + nano
    tasks = list(mteb.get_tasks(tasks=wanted, languages=["eng"]))
    assert len(tasks) == len(wanted), set(wanted) - {t.metadata.name for t in tasks}
    for name in names:
        model, revision = get(name)
        for task in tasks:
            t = task.metadata.name
            dest = OUT / f"{name}--{t}.json"
            if dest.exists():
                continue
            start = time.time()
            try:
                r = mteb.evaluate(
                    model, task, cache=None, show_progress_bar=False,
                    encode_kwargs={"batch_size": 16 if name in LARGE else 64},
                ).task_results[0]
                split = "test" if "test" in r.scores else next(iter(r.scores))
                rows = [x for x in r.scores[split] if "eng-Latn" in x["languages"]]
                score = sum(x["main_score"] for x in rows) / len(rows)
            except Exception as e:  # recorded and reported, never averaged silently
                print("FAILED", name, t, repr(e)[:300], flush=True)
                torch.cuda.empty_cache()
                continue
            dest.write_text(json.dumps({
                "model": name, "revision": revision, "task": t, "type": task.metadata.type,
                "metric": task.metadata.main_score, "split": split, "score": score,
                "mteb": mteb.__version__, "seconds": time.time() - start,
            }, indent=1) + "\n")
            print(name, t, round(100 * score, 2), f"{time.time() - start:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
