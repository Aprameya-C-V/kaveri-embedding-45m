"""Train Kaveri to give every spelling of a question the same vector."""

import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from anyscript import FORMS
from benchmark import load
from casual import casual
from indic_transfer import write
from kannada_bench import DEVICE
from kannada_data import RUN
from sound_encoder import SoundKaveri

BATCH = 32
WEIGHTS = {"kn": 0.2, "kn-latin": 0.2, "hi": 0.2, "hi-latin": 0.15, "en": 0.25}


def embed(m, texts, query, grad=True):
    x = m.prepare([("query: " if query else "passage: ") + t for t in texts], 64 if query else 192)
    with torch.set_grad_enabled(grad), torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        return m(x)


def encode_all(m, texts, query):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.empty(len(texts), 384)
    for s in range(0, len(order), 64):
        ids = order[s : s + 64]
        out[ids] = embed(m, [texts[i] for i in ids], query, False).float().cpu()
    return out


def dev_scores(m, rows, en):
    m.eval()
    out = {}
    fixed = random.Random(7)
    sets = {}
    for lang in ("kn", "hi"):
        r = [x for x in rows if lang in x]
        sets[lang] = ([x[lang][0] for x in r], [x[lang][1] for x in r])
        sets[f"{lang}-latin"] = ([casual(x[f"{lang}_latin"], fixed, lang == "hi") for x in r], sets[lang][1])
    sets["en"] = ([r["q"] for r in en], [r["d"] for r in en])
    memo = {}
    for name, (qs, docs) in sets.items():
        pool = name[:2]
        if pool not in memo:
            memo[pool] = encode_all(m, docs, False)
        s = encode_all(m, qs, True) @ memo[pool].T
        rank = (s > s.diag()[:, None]).sum(1) + 1
        out[name] = {"mrr": (1 / rank).mean().item(), "hit1": (rank == 1).float().mean().item()}
    out["score"] = sum(w * out[k]["mrr"] for k, w in WEIGHTS.items())
    m.train()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=("sound", "plain"))
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--tag", default="")
    a = p.parse_args()
    out = RUN / (a.tag or f"any-{a.arm}")
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(2)
    rng = random.Random(42)
    rows, data = load(RUN / "aligned.json"), load(RUN / "data.json")
    train = {
        "kn": rows["train"], "hi": [r for r in rows["train"] if "hi" in r],
        "ta": data["ta"]["train"], "en": data["en"]["train"],
    }
    with np.load(RUN / "teachers" / "gemma-hi-aligned.npz") as z:
        tq, td = (torch.from_numpy(z[k]).float() for k in "qd")
    assert len(tq) == len(train["hi"])
    st = SentenceTransformer(str(RUN / "labels-42" / "Kaveri"), device="cpu", local_files_only=True)
    m = SoundKaveri(st, use_sound=a.arm == "sound").to(DEVICE)
    new = [q for n, q in m.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": list(m.encoder.parameters()), "peak": 2e-5}]
    if a.arm == "sound":
        groups.append({"params": new, "peak": 5e-4})
    opt = torch.optim.AdamW(groups, lr=0, weight_decay=0.01)
    batches = []
    for _ in range(a.epochs):
        part = []
        for lang, r in train.items():
            o = list(range(len(r)))
            rng.shuffle(o)
            part += [(lang, o[i : i + BATCH]) for i in range(0, len(o) - BATCH + 1, BATCH)]
        rng.shuffle(part)
        batches += part
    batches = batches[: a.max_steps or None]
    total = len(batches)
    checks = {round(total * f) for f in (0.25, 0.5, 0.75, 1)}
    log = [{"step": 0, "dev": dev_scores(m, rows["dev"], data["en"]["dev"])}]
    best, picked = -1.0, None
    print("start", json.dumps(log[0]["dev"]), "steps", total, flush=True)
    t = time.time()
    for step, (lang, ii) in enumerate(batches, 1):
        for g in opt.param_groups:
            g["lr"] = g["peak"] * min(step / (0.1 * total), (total - step + 1) / (0.9 * total), 1)
        r = [train[lang][i] for i in ii]
        if lang in ("kn", "hi"):
            native = [x[lang][0] for x in r]
            tool = [x[f"{lang}_latin"] for x in r]
            cross = rng.random() < 0.25  # the same passage, but in English
            docs = [x["en" if cross else lang][1] for x in r]
        else:
            native, docs, cross = [x["q"] for x in r], [x["d"] for x in r], False
            tool = [x["roman"] for x in r] if lang == "ta" else None
        d = embed(m, docs, False)
        gold = torch.arange(len(r), device=d.device)
        if tool:
            latin = [casual(x, rng, lang == "hi") if rng.random() < 0.8 else x for x in tool]
            z = embed(m, native + latin, True)
            q, l = z[: len(r)], z[len(r) :]
        else:
            q, l = embed(m, native, True), None
        logits = 20 * q @ d.T
        loss = F.cross_entropy(logits, gold)
        if lang == "hi" and not cross:
            s = tq[ii] @ td[ii].T
            soft = (20 * s).softmax(1).to(d.device)
            loss = 0.5 * loss - 0.5 * (soft * logits.log_softmax(1)).sum(1).mean()
        if l is not None:
            same = 1 - (l * q.detach()).sum(1).mean()
            loss = loss + F.cross_entropy(20 * l @ d.T, gold) + 2 * same
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([q for g in opt.param_groups for q in g["params"]], 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 50 == 0:
            print(step, "loss", round(loss.item(), 3), "s/step", round((time.time() - t) / step, 3), flush=True)
        if step in checks:
            dev = dev_scores(m, rows["dev"], data["en"]["dev"])
            log.append({"step": step, "dev": dev})
            print("dev", step, json.dumps(dev), flush=True)
            if dev["score"] > best:
                best, picked = dev["score"], step
                torch.save(m.state_dict(), out / "model.pt")
    write(out / "summary.json", vars(a) | {"best_step": picked, "best_score": best, "steps": total, "seconds": time.time() - t, "log": log})
    print("selected", picked, round(best, 4), flush=True)


if __name__ == "__main__":
    main()
