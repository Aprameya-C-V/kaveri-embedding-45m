"""Compare matched training losses and export the development-selected checkpoint."""

from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from benchmark import MODELS
from indic_transfer import LANGS, RUN, SEED, read_cache, write

STUDENT = "Indic E5 Small"
ARMS = ("labels", "gemma", "fusion")


def project(x, w):
    return F.normalize(x @ w.T, dim=1) if w is not None else x


def distributions(cache, kind, n):
    s = cache[kind][:n] @ cache["d"][:n].T
    z = (s - s.mean(1, keepdim=True)) / s.std(1, keepdim=True).clamp_min(1e-6)
    return F.softmax(z * 2, dim=1)


def evaluate(embs, data, split, w=None):
    result = {}
    hits = {}
    for lang, vectors in embs.items():
        lengths = {k: len(v) for k, v in data[lang].items()}
        offset = lengths["train"] + (lengths["dev"] if split == "test" else 0)
        n = lengths[split]
        ix = torch.cat(
            [torch.arange(lengths["train"]), torch.arange(offset, offset + n)]
        )
        d = project(vectors["d"][ix], w)
        for variant in ("q", "r") if lang != "en" else ("q",):
            key = lang + ("-romanized" if variant == "r" else "")
            q = project(vectors[variant][offset : offset + n], w)
            order = (q @ d.T).argsort(dim=1, descending=True, stable=True)[:, :3]
            want = torch.arange(lengths["train"], lengths["train"] + n)[:, None]
            correct = order == want
            result[key] = {
                "hit3": correct.any(1).float().mean().item(),
                "hit1": correct[:, 0].float().mean().item(),
                "n": n,
                "docs": len(d),
            }
            hits[key] = correct.any(1).int().tolist()
    return result, hits


def macro(report, keys):
    return float(np.mean([report[k]["hit3"] for k in keys]))


def criterion(report):
    native = macro(report, LANGS)
    roman = macro(report, [k + "-romanized" for k in LANGS])
    return 0.4 * native + 0.4 * roman + 0.2 * report["en"]["hit3"]


def optimize(embs, gemma, data, arm, lr, mix, start_score):
    eye = torch.eye(embs["en"]["q"].shape[1])
    w = torch.nn.Parameter(eye.clone())
    opt = torch.optim.AdamW([w], lr=lr, weight_decay=0)
    rng = torch.Generator().manual_seed(SEED)
    train = {}
    for lang, x in embs.items():
        n = len(data[lang]["train"])
        train[lang] = {}
        for role in ("q", "r") if lang != "en" else ("q",):
            soft = None
            if arm != "labels":
                soft = distributions(gemma[lang], role, n)
                if arm == "fusion":
                    soft = 0.5 * (soft + distributions(x, role, n))
            train[lang][role] = (x[role][:n], x["d"][:n], soft)
    history = []
    best = (start_score, 0, eye)
    for epoch in range(1, 9):
        for _ in range(12):
            opt.zero_grad()
            # Equal update weight for each language, with native and romanized variants.
            for lang, views in train.items():
                for q, d, soft in views.values():
                    i = torch.randperm(len(q), generator=rng)[:48]
                    s = 20 * project(q[i], w) @ project(d, w).T
                    gold = F.cross_entropy(s, i)
                    loss = (
                        gold
                        if soft is None
                        else (1 - mix) * gold
                        - mix * (soft[i] * s.log_softmax(1)).sum(1).mean()
                    )
                    (loss / (len(train) * len(views))).backward()
            ((w - eye).square().sum() / len(w)).backward()
            torch.nn.utils.clip_grad_norm_([w], 1, error_if_nonfinite=True)
            opt.step()
        with torch.no_grad():
            dev, _ = evaluate(embs, data, "dev", w)
            s = criterion(dev)
            history.append({"epoch": epoch, "dev": dev, "score": s})
            if s > best[0]:
                best = (s, epoch, w.detach().clone())
    return best, history


def export(w, export_dir, recipe):
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Dense, Normalize

    base = Path(MODELS[STUDENT][0].read_text().strip())
    m = SentenceTransformer(str(base), device="cpu", local_files_only=True)
    layer = Dense(
        w.shape[1], w.shape[0], bias=False, activation_function=torch.nn.Identity()
    )
    with torch.no_grad():
        layer.linear.weight.copy_(w)
    m.add_module("projection", layer)
    m.add_module("final_norm", Normalize())
    m.max_seq_length = 192
    export_dir.parent.mkdir(parents=True, exist_ok=True)
    m.save_pretrained(str(export_dir))
    expected = m.encode(
        ["ಎಲ್ಲಿ ಸಿಗುತ್ತದೆ?", "Python Unicode strings"],
        prompt_name="query",
        normalize_embeddings=True,
    )
    restored = SentenceTransformer(str(export_dir), device="cpu", local_files_only=True)
    actual = restored.encode(
        ["ಎಲ್ಲಿ ಸಿಗುತ್ತದೆ?", "Python Unicode strings"],
        prompt_name="query",
        normalize_embeddings=True,
    )
    np.testing.assert_allclose(expected, actual, atol=1e-5)
    (export_dir / "README.md").write_text(
        "# Kaveri\n\nMultilingual retrieval candidate from cidcodes/indic-e5-small. "
        "Use query and document prompts. Normalize embeddings and re-index for this checkpoint. "
        "See the repository's Indic transfer report before selecting a deployment checkpoint.\n"
    )


def fit(data):
    t = time.monotonic()
    torch.set_num_threads(2)
    embs = {l: read_cache(STUDENT, l) for l in data}
    google = {l: read_cache("EmbeddingGemma 2", l) for l in data}
    baseline, _ = evaluate(embs, data, "dev")
    start = criterion(baseline)
    outcomes = {}
    weights = {}
    for arm in ARMS:
        for lr in (0.0001, 0.0003):
            mix = 0 if arm == "labels" else 0.65
            best, history = optimize(embs, google, data, arm, lr, mix, start)
            k = f"{arm}-{lr}"
            outcomes[k] = {
                "arm": arm,
                "lr": lr,
                "mix": mix,
                "epoch": best[1],
                "score": best[0],
                "history": history,
            }
            weights[k] = best[2]
            print(
                k,
                "selected epoch",
                best[1],
                "validation",
                round(best[0], 4),
                flush=True,
            )
    selected = max(outcomes, key=lambda k: outcomes[k]["score"])
    chosen_by_arm = {
        arm: max(
            (k for k in outcomes if outcomes[k]["arm"] == arm),
            key=lambda k: outcomes[k]["score"],
        )
        for arm in ARMS
    }
    write(
        RUN / "selection.json",
        {
            "selected": selected,
            "arm_selection": chosen_by_arm,
            "baseline": baseline,
            "trials": outcomes,
        },
    )
    export(weights[selected], RUN / "Kaveri", selected)
    teacher_pick = chosen_by_arm["fusion"]
    export(weights[teacher_pick], RUN / "distilled" / "Kaveri", teacher_pick)
    torch.save(weights[selected], RUN / "projection.pt")
    test = {}
    for name, cache, w in [
        ("Indic E5 Small", embs, None),
        ("EmbeddingGemma 2", google, None),
        ("English Kaveri", {"en": read_cache("Kaveri", "en")}, None),
        *((arm, embs, weights[k]) for arm, k in chosen_by_arm.items()),
    ]:
        scores, hits = evaluate(cache, data, "test", w)
        test[name] = {"metrics": scores, "hits": hits}
    report = {
        "selected": selected,
        "arm_selection": chosen_by_arm,
        "test": test,
        "seconds": time.monotonic() - t,
    }
    write(RUN / "results.json", report)
    print("Saved checkpoint", selected, "and held-out results", flush=True)
