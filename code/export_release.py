"""Export the release model to ONNX (full and 8-bit) and compare with PyTorch."""

from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer

from export_onnx import Embed, session

MODEL = Path("release/Kaveri")


def main():
    torch.set_num_threads(4)
    st = SentenceTransformer(str(MODEL), device="cpu", trust_remote_code=True, local_files_only=True)
    net, out = Embed(st[0].auto_model.eval()).eval(), MODEL / "onnx"
    out.mkdir(exist_ok=True)
    x = st.tokenizer(["query: ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?", "passage: Bengaluru is the capital of Karnataka."], return_tensors="pt", padding=True)
    axes, full, small = {0: "batch", 1: "tokens"}, out / "model.onnx", out / "model_quantized.onnx"
    torch.onnx.export(net, (x["input_ids"], x["attention_mask"]), str(full), input_names=["input_ids", "attention_mask"],
                      output_names=["embedding"], opset_version=17, dynamo=False,
                      dynamic_axes={"input_ids": axes, "attention_mask": axes, "embedding": {0: "batch"}})
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8, per_channel=True)
    texts = ["query: ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?", "query: karnatakada rajadhani yavudu", "query: भारत की राजधानी क्या है?", "query: bharat ki rajdhani kya hai",
             "query: தமிழ்நாட்டின் தலைநகரம் எது?", "query: What is the capital of Karnataka?", "passage: Bengaluru is the capital of Karnataka. " * 12]
    want = st.encode(texts, normalize_embeddings=True)
    for p in (full, small):
        s = session(p)
        for size in (1, len(texts)):  # alone and in one mixed-script batch
            z = []
            for i in range(0, len(texts), size):
                t = st.tokenizer(texts[i:i + size], return_tensors="np", padding=True)
                z.append(s.run(None, {k: t[k].astype(np.int64) for k in ("input_ids", "attention_mask")})[0])
            print(p.name, f"{p.stat().st_size / 1e6:.0f} MB", "batch", size, "lowest match", round(float((np.vstack(z) * want).sum(1).min()), 4))


if __name__ == "__main__":
    main()
