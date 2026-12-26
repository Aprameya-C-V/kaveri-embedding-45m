"""Script switch: Indic-script text uses Kaveri as is, other text adds a small low-rank add-on.

The add-on is a truncated SVD of (retrained weights - Kaveri weights). Nothing is trained.
Rule, set before scoring: at most 60M parameters, English dev MRR within 0.005 of today,
then the best English-letter dev MRR (mean of Kannada and Hindi).
"""

import random
import re

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from anyscript import OUT as ANY
from benchmark import load
from blend_study import NOW, parts
from casual import casual
from indic_transfer import write
from kannada_bench import per_query, test_sets
from kannada_data import RUN
from sound_encoder import SoundKaveri
from sound_train import encode_all

INDIC = re.compile(r"[\u0900-\u0D7F]")
RANKS, SCALES = (16, 32, 64), (0.75, 1.0)
SETS = ("belebele", "msmarco", "scidocs", "indicqa")


def factors(now, new):
    """Full SVD once per matrix. Vectors (biases, norms) are kept whole."""
    out = {}
    for k, v in now.items():
        if v.is_floating_point():
            d = (new[k].float() - v.float()).cuda()
            out[k] = torch.linalg.svd(d, full_matrices=False) if d.ndim == 2 else d
    return out


def add_on(now, fac, rank, scale):
    sd, size = {}, 0
    for k, v in now.items():
        f = fac.get(k)
        if f is None:
            sd[k] = v
        elif isinstance(f, torch.Tensor):
            sd[k], size = v.float() + scale * f.cpu(), size + f.numel()
        else:
            u, s, vh = f
            sd[k] = v.float() + scale * ((u[:, :rank] * s[:rank]) @ vh[:rank]).cpu()
            size += rank * (u.shape[0] + vh.shape[1])
    return sd, size


class Switch:
    def __init__(self, now, other):
        self.models = []
        for sd in (now, other):
            st = SentenceTransformer(str(NOW), device="cuda", local_files_only=True)
            st[0].auto_model.load_state_dict(sd)
            self.models.append(SoundKaveri(st, use_sound=False).to("cuda").eval())

    def encode(self, texts, query):
        out = np.zeros((len(texts), 384), np.float32)
        for want, m in zip((True, False), self.models):
            i = [n for n, t in enumerate(texts) if bool(INDIC.search(t)) == want]
            if i:
                out[i] = encode_all(m, [texts[n] for n in i], query).numpy()
        return out


def dev(sw, rows, en):
    fixed, out = random.Random(7), {}
    for x in ("kn", "hi"):
        r = [a for a in rows if x in a]
        d = sw.encode([a[x][1] for a in r], False)
        for name, qs in ((x, [a[x][0] for a in r]), (f"{x}-latin", [casual(a[f"{x}_latin"], fixed, x == "hi") for a in r])):
            out[name] = mrr(sw.encode(qs, True) @ d.T)
    out["en"] = mrr(sw.encode([r["q"] for r in en], True) @ sw.encode([r["d"] for r in en], False).T)
    return out


def mrr(s):
    return float((1 / ((s > np.diag(s)[:, None]).sum(1) + 1)).mean())


def test(sw):
    data, res = load(RUN / "anyscript.json"), {"anyscript": {}, "sets": {}}
    z = {f: sw.encode(q, True) for f, q in data["queries"].items()}
    for c in ("kn", "en", "hi"):
        d = sw.encode(data["docs"][c], False)
        res["anyscript"][c] = {f: per_query(q, d, [[g] for g in data["gold"]]) for f, q in z.items()}
    tests, roman = test_sets()
    for s, t in tests.items():
        d = sw.encode(t["docs"], False)
        res["sets"][s] = {"native": per_query(sw.encode(t["queries"], True), d, t["gold"])}
        if s in roman:
            res["sets"][s]["roman"] = per_query(sw.encode(roman[s], True), d, t["gold"])
    return res


def table(res):
    h = lambda c, f: np.array(res["anyscript"][c][f]["hit1"], float)  # noqa: E731
    n = lambda s, v: np.array(res["sets"][s][v]["ndcg10"], float)  # noqa: E731
    return {
        "kn": [h("kn", "kn")], "kn-latin": [h("kn", "kn-latin")], "en>kn": [h("kn", "en")],
        "hi>hi": [h("hi", "hi")], "hi-latin>hi": [h("hi", "hi-latin")],
        "all three": [h("kn", "kn") * h("kn", "kn-latin") * h("kn", "en")],
        "kannada search": [n(s, "native") for s in SETS], "search in English letters": [n(s, "roman") for s in SETS],
        "english": [n("english", "native")],
    }


def main():
    torch.set_num_threads(2)
    _, now, new = parts()
    fac, base = factors(now, new), sum(v.numel() for v in now.values() if v.is_floating_point())
    rows, en = load(RUN / "aligned.json")["dev"], load(RUN / "data.json")["en"]["dev"]
    today = dev(Switch(now, now), rows, en)
    show = lambda d: {k: round(100 * v, 1) for k, v in d.items()}  # noqa: E731
    print("today", show(today), flush=True)
    tried = []
    for rank in RANKS:
        for scale in SCALES:
            sd, extra = add_on(now, fac, rank, scale)
            d = dev(Switch(now, sd), rows, en)
            assert d["kn"] == today["kn"] and d["hi"] == today["hi"]
            tried.append({"rank": rank, "scale": scale, "params": base + extra, "dev": d})
            print(rank, scale, f"{(base + extra) / 1e6:.1f}M", show(d), flush=True)
            torch.cuda.empty_cache()
    ok = [t for t in tried if t["params"] <= 60e6 and t["dev"]["en"] >= today["en"] - 0.005]
    assert ok, "no add-on passed the rule"
    best = max(ok, key=lambda t: t["dev"]["kn-latin"] + t["dev"]["hi-latin"])
    print("PICK", best["rank"], best["scale"], f"{best['params'] / 1e6:.1f}M", flush=True)
    write(RUN / "switch.json", {"today": today, "tried": tried, "pick": best})
    res = test(Switch(now, add_on(now, fac, best["rank"], best["scale"])[0]))
    write(ANY / "versions-switch.json", res)
    got, rng = table(res), np.random.default_rng(0)
    for other in ("now", "blend"):
        ref = table(load(ANY / f"versions-{other}.json"))
        print("== switch against", other)
        for k in got:
            boot = np.mean([(a - b)[rng.integers(0, len(a), (3000, len(a)))].mean(1) for a, b in zip(got[k], ref[k])], 0)
            x, y = (100 * np.mean([v.mean() for v in t[k]]) for t in (ref, got))
            print(f"{k}: {x:.1f} -> {y:.1f}  {y - x:+.1f} ({100 * np.quantile(boot, .025):+.1f} to {100 * np.quantile(boot, .975):+.1f})", flush=True)


if __name__ == "__main__":
    main()
