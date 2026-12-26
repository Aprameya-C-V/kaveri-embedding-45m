"""Search scores and speed of the 8-bit release on the Mac CPU."""

import time

import numpy as np
from tokenizers import Tokenizer

from benchmark import load
from export_onnx import session
from indic_transfer import write
from kannada_bench import per_query, test_sets
from pathlib import Path

MODEL = Path("release/Kaveri")


def main():
    s, tok = session(MODEL / "onnx/model_quantized.onnx"), Tokenizer.from_file(str(MODEL / "tokenizer.json"))

    def encode(texts, prefix, cap):
        tok.enable_truncation(cap)
        ids = [e.ids for e in tok.encode_batch([prefix + t for t in texts])]
        out, order = np.zeros((len(ids), 384), np.float32), np.argsort([len(i) for i in ids])
        for k in range(0, len(order), 16):
            b = order[k:k + 16]
            x = np.ones((len(b), max(len(ids[i]) for i in b)), np.int64)
            for r, i in enumerate(b):
                x[r, :len(ids[i])] = ids[i]
            out[b] = s.run(None, {"input_ids": x, "attention_mask": (x != 1).astype(np.int64)})[0]
        return out

    tests, roman = test_sets()
    full, res = load(Path("results/anyscript/versions-small.json"))["sets"], {}
    for name in ("belebele", "indicqa"):
        t = tests[name]
        d = encode(t["docs"], "passage: ", 192)
        for view, qs in (("native", t["queries"]), ("roman", roman[name])):
            r = per_query(encode(qs, "query: ", 64), d, t["gold"])
            res[f"{name}-{view}"] = {"full": 100 * float(np.mean(full[name][view]["ndcg10"])), "int8": 100 * float(np.mean(r["ndcg10"]))}
        print(name, {k: {a: round(b, 1) for a, b in v.items()} for k, v in res.items() if k.startswith(name)}, flush=True)
    ms = []
    for q in tests["indicqa"]["queries"][:100]:
        a = time.perf_counter()
        encode([q], "query: ", 64)
        ms.append(1000 * (time.perf_counter() - a))
    res["query_ms_median_mac_cpu"] = float(np.median(ms))
    write(Path("results/release-int8.json"), res)
    print("median ms", round(res["query_ms_median_mac_cpu"], 1))


if __name__ == "__main__":
    main()
