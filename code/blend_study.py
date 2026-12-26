"""Blend the base model, today's Kaveri and the retrained one; judge on development data only."""

import sys
import warnings
from pathlib import Path

import mteb
import numpy as np
import torch
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score

from benchmark import load
from indic_transfer import write
from kannada_data import RUN
from sound_encoder import SoundKaveri
from sound_train import dev_scores

warnings.filterwarnings("ignore")
OUT = RUN / "blends"
NOW, NEW = RUN / "labels-42" / "Kaveri", RUN / "final" / "Kaveri"


def parts():
    base = Path(Path("data/practical-bench/indic-e5-small.path").read_text().strip())
    return [load_file(p / "model.safetensors") for p in (base, NOW, NEW)]


def blend(w, sd):
    return {k: sum(a * s[k].float() for a, s in zip(w, sd)) if v.is_floating_point() else v for k, v in sd[1].items()}


def probes():
    """Labelled text from train and validation splits. Test splits are never read."""
    out = {}
    t = mteb.get_task("IndicSentimentClassification", hf_subsets=["kn", "hi"])
    t.load_data()
    out |= {f"sentiment-{s}": (t.dataset[s]["train"]["text"], t.dataset[s]["train"]["label"]) for s in ("kn", "hi")}
    t = mteb.get_task("SIB200Classification.v3", hf_subsets=["kan_Knda", "hin_Deva", "eng_Latn"])
    t.load_data()
    for s in t.dataset:
        d = [t.dataset[s][x] for x in ("train", "validation")]
        out[f"topic-{s[:3]}"] = (sum([list(x["text"]) for x in d], []), sum([list(x["label"]) for x in d], []))
    t = mteb.get_task("MassiveIntentClassification", hf_subsets=["kn", "hi", "en"])
    t.load_data()
    for s in ("kn", "hi", "en"):
        v = t.dataset[s]["validation"]
        out[f"intent-{s}"] = (v["text"], v["label"])
    return {k: (list(x), np.array(y)) for k, (x, y) in out.items()}


def probe(st, x, y):
    n = np.unique(y, return_counts=True)
    keep = np.isin(y, n[0][n[1] >= 3])
    z = st.encode(["query: " + t for t, k in zip(x, keep) if k], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    cv = RepeatedStratifiedKFold(n_splits=3, n_repeats=5 if len(z) < 500 else 1, random_state=0)
    return float(cross_val_score(LogisticRegression(max_iter=200), z, y[keep], cv=cv).mean())


def main():
    torch.set_num_threads(2)
    part, of = map(int, sys.argv[1].split("/"))
    grid = [(a / 4, b / 4, (4 - a - b) / 4) for a in range(5) for b in range(5 - a)]
    sd, sets = parts(), probes()
    rows, en = load(RUN / "aligned.json")["dev"], load(RUN / "data.json")["en"]["dev"]
    OUT.mkdir(exist_ok=True)
    st = SentenceTransformer(str(NOW), device="cuda", local_files_only=True)
    st.max_seq_length = 256
    m = SoundKaveri(st, use_sound=False).to("cuda")
    for w in grid[part::of]:
        st[0].auto_model.load_state_dict(blend(w, sd))
        st.eval()
        d = dev_scores(m, rows, en)
        st.eval()
        p = {k: probe(st, *v) for k, v in sets.items()}
        mean = lambda s: float(np.mean([v for k, v in p.items() if k.startswith(s)]))  # noqa: E731
        r = {"weights": w, "search": d, "probes": p, "groups": {"search": d["score"], "sentiment": mean("sentiment"), "topic": mean("topic"), "intent": mean("intent")}}
        r["overall"] = float(np.mean(list(r["groups"].values())))
        write(OUT / ("-".join(f"{int(100 * x):03d}" for x in w) + ".json"), r)
        print(w, round(100 * r["overall"], 2), {k: round(100 * v, 1) for k, v in r["groups"].items()},
              "mrr", {k: round(100 * d[k]["mrr"], 1) for k in ("kn", "kn-latin", "hi", "hi-latin", "en")}, flush=True)


if __name__ == "__main__":
    main()
