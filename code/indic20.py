"""Run the full MTEB Indic benchmark (20 tasks) on one model folder."""

import json
import sys
import time
import warnings
from pathlib import Path

import mteb
import torch
from mteb.models.sentence_transformer_wrapper import SentenceTransformerEncoderWrapper
from sentence_transformers import SentenceTransformer

from trio_run import E5

warnings.filterwarnings("ignore")


def main():
    folder, label = sys.argv[1:3]
    part, of = map(int, sys.argv[3].split("/"))
    out = Path("results/indic20")
    out.mkdir(parents=True, exist_ok=True)
    st = SentenceTransformer(folder, device="cuda", trust_remote_code=True, local_files_only=True)
    st.max_seq_length = 512
    model, bad = SentenceTransformerEncoderWrapper(st, model_prompts=E5), 0
    for t in list(mteb.get_benchmark("MTEB(Indic)").tasks)[part::of]:
        name, start = t.metadata.name, time.time()
        dest = out / f"{label}--{name}.json"
        if dest.exists():
            continue
        try:
            r = mteb.evaluate(model, t, cache=None, show_progress_bar=False, encode_kwargs={"batch_size": 128}).task_results[0]
            splits = {s: {x["hf_subset"]: x["main_score"] for x in v} for s, v in r.scores.items()}
            score = r.get_score()
        except Exception as e:
            bad += 1
            print("FAILED", name, repr(e)[:300], flush=True)
            torch.cuda.empty_cache()
            continue
        dest.write_text(json.dumps({"model": label, "task": name, "type": t.metadata.type, "metric": t.metadata.main_score, "score": score, "splits": splits, "mteb": mteb.__version__}, indent=1) + "\n")
        print("DONE", name, t.metadata.type, round(100 * score, 2), f"{time.time() - start:.0f}s", flush=True)
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
