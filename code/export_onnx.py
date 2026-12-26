"""Export Kaveri to ONNX and make an 8-bit copy that runs without PyTorch."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer

MODEL = Path("runs/kaveri").resolve()
OUT = MODEL / "onnx"


class Embed(torch.nn.Module):
    """Mean pooling and normalization are inside the graph."""

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, input_ids, attention_mask):
        h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        m = attention_mask.unsqueeze(-1).to(h.dtype)
        z = (h * m).sum(1) / m.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(z, dim=1)


def session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 4
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def main():
    torch.set_num_threads(4)
    st = SentenceTransformer(str(MODEL), device="cpu", local_files_only=True)
    net = st[0].auto_model.eval()
    net.set_attn_implementation("eager")
    OUT.mkdir(exist_ok=True)
    texts = ["query: ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?", "passage: Bengaluru is the capital of Karnataka."]
    x = st.tokenizer(texts, return_tensors="pt", padding=True)
    args = (x["input_ids"], x["attention_mask"])
    full = OUT / "model.onnx"
    axes = {0: "batch", 1: "tokens"}
    torch.onnx.export(
        Embed(net).eval(), args, str(full), input_names=["input_ids", "attention_mask"],
        output_names=["embedding"], opset_version=17, dynamo=False,
        dynamic_axes={"input_ids": axes, "attention_mask": axes, "embedding": {0: "batch"}},
    )
    small = OUT / "model_quantized.onnx"
    quantize_dynamic(str(full), str(small), weight_type=QuantType.QInt8, per_channel=True)
    want = st.encode(texts, normalize_embeddings=True)
    feed = {k: v.numpy() for k, v in zip(("input_ids", "attention_mask"), args)}
    for p in (full, small):
        z = session(p).run(None, feed)[0]
        print(p.name, f"{p.stat().st_size / 1e6:.0f} MB", "cosine to PyTorch", np.round((z * want).sum(1), 4))


if __name__ == "__main__":
    main()
