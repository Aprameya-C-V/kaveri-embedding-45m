"""Public benchmarks across all the Indian languages each one offers."""

import json
import sys
import time
import warnings

import mteb
import torch

import mteb_run
from trio_run import OUT as _, get  # noqa: F401
from pathlib import Path

warnings.filterwarnings("ignore")
OUT = Path("results/indic")
LANGS = {"asm", "ben", "guj", "hin", "kan", "mal", "mar", "npi", "nep", "ory", "ori", "pan", "san", "tam", "tel", "urd"}
TASKS = ("IndicCrosslingualSTS", "BelebeleRetrieval", "MassiveIntentClassification", "IndicSentimentClassification", "DakshinaBitextMining")


def subsets(name):
    """Languages paired with themselves, except STS (with English) and Dakshina (with their Latin spelling)."""
    keep = []
    for k, v in mteb.get_task(name).metadata.eval_langs.items():
        langs, scripts = {x[:3] for x in v}, {x[4:] for x in v}
        if not langs - {"eng"} or not langs - {"eng"} <= LANGS:
            continue
        if name == "BelebeleRetrieval" and (len(langs) > 1 or scripts != {v[0][4:]} or "Latn" in scripts):
            continue
        keep.append(k)
    return keep


def main():
    names, only = sys.argv[1].split(","), sys.argv[2:] or TASKS
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for name in names:
        model, revision = get(name)
        label = {"release/Kaveri": "kaveri", "release/Kaveri10": "kaveri10"}.get(name, name)
        for t in only:
            dest = OUT / f"{label}--{t}.json"
            if dest.exists():
                continue
            start, subs = time.time(), subsets(t)
            try:
                r = mteb.evaluate(model, mteb.get_task(t, hf_subsets=subs, eval_splits=["test"]), cache=None, show_progress_bar=False,
                                  encode_kwargs={"batch_size": 16 if name in mteb_run.LARGE else 64}).task_results[0]
                scores = {x["hf_subset"]: x["main_score"] for x in r.scores["test"]}
                assert set(scores) == set(subs)
            except Exception as e:
                bad += 1
                print("FAILED", name, t, repr(e)[:300], flush=True)
                torch.cuda.empty_cache()
                continue
            dest.write_text(json.dumps({"model": label, "revision": revision, "task": t, "scores": scores, "mteb": mteb.__version__}, indent=1) + "\n")
            print("SCORE", label, t, len(scores), round(100 * sum(scores.values()) / len(scores), 1), f"{time.time() - start:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
