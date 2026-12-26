"""Compare pinned encoders on shared retrieval indexes without updating weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = Path("data/practical-bench")
OUT = Path("results/practical-bench")
HANDOFF = Path("runs/gpu-handoff/trained")
INSTRUCT = "Represent this sentence for searching relevant passages: "
MODELS = {
    "Kaveri": (HANDOFF / "exported/Kaveri", "", ""),
    "MiniLM": (Path("data/sentence-transformers.path"), "", ""),
    "EmbeddingGemma 2": (
        Path("data/google.path"),
        "Retrieval-query",
        "Retrieval-document",
    ),
    "Qwen3 0.6B": (Path("data/Qwen.path"), "query", "document"),
    "BGE small": (Path("data/bge.path"), INSTRUCT, ""),
    "Mixedbread Large": (ROOT / "mxbai-embed-large-v1.path", INSTRUCT, ""),
    "Indic E5 Small": (ROOT / "indic-e5-small.path", "query: ", "passage: "),
    "AltSlate Indic": (ROOT / "indic-embed-small.path", "", ""),
    "Krutrim Vyakyarth": (ROOT / "vyakyarth.path", "", ""),
}
LANGS = {"hi": "Hindi", "kn": "Kannada", "ta": "Tamil"}


def load(path):
    return json.loads(path.read_text())


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def english():
    splits = [Path("runs/gpu-kit/data") / f"{s}.jsonl" for s in ("train", "test")]
    manifest = load(Path("sprint/manifest.json"))
    for path in splits:
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == manifest[path.stem]["sha256"]
        )
    train, test = [list(map(json.loads, f.read_text().splitlines())) for f in splits]
    return (
        [x["d"] for x in train + test],
        [x["q"] for x in test],
        np.arange(len(test)) + len(train),
        [x["kind"] for x in test],
    )


def indic(lang):
    path = ROOT / f"{lang}.json"
    manifest = OUT / "input-manifest.json"
    if manifest.exists():
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == load(manifest)["sha256"][path.name]
        )
    by_doc = {}
    for article in load(path)["data"]:
        for passage in article["paragraphs"]:
            doc = " ".join(passage["context"].split())
            for item in passage["qas"]:
                q = " ".join(item["question"].split())
                if (
                    q
                    and doc
                    and any(a.get("text", "").strip() for a in item["answers"])
                ):
                    by_doc.setdefault(doc, set()).add(q)
    docs = sorted(by_doc, key=digest)[:192]
    questions, ids, seen = [], [], set()
    for i, doc in enumerate(docs):
        q = next((q for q in sorted(by_doc[doc], key=digest) if q not in seen), None)
        if q:
            questions.append(q)
            ids.append(i)
            seen.add(q)
    return docs, questions, np.asarray(ids), [LANGS[lang]] * len(ids)


def encoder(name, device):
    path, query, doc = MODELS[name]
    if path.suffix == ".path":
        path = Path(path.read_text().strip())
    opts = {}
    if name == "EmbeddingGemma 2":
        opts["config_kwargs"] = {"vision_config": None, "audio_config": None}
    if device == "mps":
        opts["model_kwargs"] = {"dtype": torch.float16, "attn_implementation": "eager"}
    m = SentenceTransformer(str(path), device=device, local_files_only=True, **opts)
    if name == "Qwen3 0.6B":
        m.tokenizer.padding_side = "left"

    def encode(texts, is_query):
        m.max_seq_length = 64 if is_query else 192
        prefix = query if is_query else doc
        kwargs = {}
        if prefix:
            kwargs[
                "prompt_name"
                if name in {"EmbeddingGemma 2", "Qwen3 0.6B"}
                else "prompt"
            ] = prefix
        z = m.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
            **kwargs,
        )
        return z.astype("float32")

    return encode


def score(encode, tasks):
    docs, q, expected, groups = tasks
    z = encode(docs, False)
    x = encode(q, True)
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Nonfinite embeddings")
    z /= np.linalg.norm(z, axis=1, keepdims=True).clip(1e-8)
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)
    order = np.argsort(-(x @ z.T), axis=1, kind="stable")[:, :3]
    h1 = order[:, 0] == expected
    h3 = (order == expected[:, None]).any(axis=1)
    groups = np.asarray(groups)
    return {
        "docs": len(docs),
        "queries": len(q),
        "dimensions": z.shape[1],
        "hits": h3.astype(int).tolist(),
        "scores": {
            g: {
                "queries": int((groups == g).sum()),
                "hit1": float(h1[groups == g].mean()),
                "hit3": float(h3[groups == g].mean()),
            }
            for g in sorted(set(groups))
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("corpora", nargs="+", choices=["en", *LANGS])
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    a = p.parse_args()
    torch.set_num_threads(2)
    key = a.model.lower().replace(" ", "-")
    encode = encoder(a.model, a.device)
    for corpus in a.corpora:
        dest = OUT / f"{key}-{corpus}.json"
        if dest.exists():
            print("Already scored", dest, flush=True)
            continue
        result = score(encode, english() if corpus == "en" else indic(corpus))
        result.update(model=a.model, corpus=corpus, device=a.device)
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        tmp.replace(dest)
        print(a.model, corpus, result["scores"], flush=True)


if __name__ == "__main__":
    main()
