"""Build the one Kaveri release folder from the two finished checkpoints. Nothing is trained."""

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from script_switch import INDIC

NOW, NEW = Path("runs/kannada-full/labels-42/Kaveri"), Path("runs/kannada-full/final/Kaveri")
OUT, FILES = Path("release/Kaveri"), Path("sprint/release_files")
RANK, SCALE = 64, 0.75  # chosen on development questions, see runs/kannada-full/switch.json
NAMES = {
    "attention.self.query": "query", "attention.self.key": "key", "attention.self.value": "value",
    "attention.output.dense": "attention_out", "attention.output.LayerNorm": "attention_norm",
    "intermediate.dense": "expand", "output.dense": "shrink", "output.LayerNorm": "output_norm",
}


def main():
    now, new = (load_file(p / "model.safetensors") for p in (NOW, NEW))
    out = {}

    def low_rank(k):
        u, s, vh = torch.linalg.svd((new[k] - now[k]).float(), full_matrices=False)
        return SCALE * u[:, :RANK] * s[:RANK], vh[:RANK]

    def matrix(src, dst):
        out[f"{dst}.weight"] = now[f"{src}.weight"]
        out[f"{dst}.addon_up"], out[f"{dst}.addon_down"] = low_rank(f"{src}.weight")

    def vector(src, dst):
        out[dst], a = now[src], dst.rpartition(".")
        out[f"{a[0]}.addon_{a[2]}" if a[0] else f"addon_{a[2]}"] = SCALE * (new[src] - now[src])

    matrix("embeddings.word_embeddings", "words")
    matrix("embeddings.position_embeddings", "positions")
    seg = "embeddings.token_type_embeddings.weight"
    out["segment"], out["addon_segment"] = now[seg][0], SCALE * (new[seg] - now[seg])[0]
    for v in ("weight", "bias"):
        vector(f"embeddings.LayerNorm.{v}", f"norm.{v}")
    for i in range(12):
        for src, dst in NAMES.items():
            s, d = f"encoder.layer.{i}.{src}", f"layers.{i}.{dst}"
            if "Norm" in src:
                vector(f"{s}.weight", f"{d}.weight")
            else:
                matrix(s, d)
            vector(f"{s}.bias", f"{d}.bias")
    tok = AutoTokenizer.from_pretrained(str(NOW), local_files_only=True)
    out["indic_tokens"] = torch.tensor([bool(INDIC.search(t)) for t in tok.convert_ids_to_tokens(range(65536))])
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    for f in ("tokenizer.json", "tokenizer_config.json", "config_sentence_transformers.json", "sentence_bert_config.json", "modules.json"):
        shutil.copy(NOW / f, OUT / f)
    for f in ("1_Pooling", "2_Normalize"):
        shutil.copytree(NOW / f, OUT / f)
    for f in ("configuration_kaveri.py", "modeling_kaveri.py"):
        shutil.copy(FILES / f, OUT / f)
    save_file({k: v.contiguous().clone() for k, v in out.items()}, OUT / "model.safetensors", metadata={"format": "pt"})
    (OUT / "config.json").write_text(json.dumps({
        "architectures": ["KaveriModel"], "model_type": "kaveri", "dtype": "float32",
        "auto_map": {"AutoConfig": "configuration_kaveri.KaveriConfig", "AutoModel": "modeling_kaveri.KaveriModel"},
        "vocab_size": 65536, "hidden_size": 384, "num_hidden_layers": 12, "num_attention_heads": 12,
        "intermediate_size": 1536, "max_position_embeddings": 512, "layer_norm_eps": 1e-12, "addon_rank": RANK, "pad_token_id": 1,
    }, indent=2) + "\n")
    n = sum(v.numel() for v in out.values() if v.is_floating_point())
    add = sum(v.numel() for k, v in out.items() if "addon_" in k)
    print(f"parameters {n:,} of which add-on {add:,}; Indic tokens {int(out['indic_tokens'].sum()):,}; {(OUT / 'model.safetensors').stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
