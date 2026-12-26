"""Score the 10-layer Kaveri on the same search tests as today's release."""

import numpy as np
from sentence_transformers import SentenceTransformer

import script_switch as s
from anyscript import OUT as ANY
from benchmark import load
from indic_transfer import write


class Model:
    def __init__(self, path):
        self.m = SentenceTransformer(path, device="cuda", trust_remote_code=True, local_files_only=True)

    def encode(self, texts, query):
        self.m.max_seq_length = 64 if query else 192
        return self.m.encode(texts, prompt_name="query" if query else "document", batch_size=64, normalize_embeddings=True, show_progress_bar=False)


def main():
    res = s.test(Model("runs/kannada-full/small/Kaveri"))
    write(ANY / "versions-small.json", res)
    got, ref, rng = s.table(res), s.table(load(ANY / "versions-release.json")), np.random.default_rng(0)
    for k in got:
        boot = np.mean([(a - b)[rng.integers(0, len(a), (3000, len(a)))].mean(1) for a, b in zip(got[k], ref[k])], 0)
        x, y = (100 * np.mean([v.mean() for v in t[k]]) for t in (ref, got))
        print(f"TEST {k}: {x:.1f} -> {y:.1f}  {y - x:+.1f} ({100 * np.quantile(boot, .025):+.1f} to {100 * np.quantile(boot, .975):+.1f})", flush=True)


if __name__ == "__main__":
    main()
