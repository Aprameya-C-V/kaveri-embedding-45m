"""Train a 10-layer Kaveri with a small script switch to copy the full model."""

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from sentence_transformers import SentenceTransformer

from benchmark import load
from blend_study import NOW, parts
from build_release import NAMES
from casual import casual
from indic_transfer import write
from kannada_data import RUN
from release_files.configuration_kaveri import KaveriConfig
from release_files.modeling_kaveri import KaveriModel
from script_switch import INDIC, dev
from small_data import LANGS

KEEP, RANK = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11], 16
DEV = "cuda"


def teachers():
    """Native text: half starting model, half Kaveri. English: the same mix on Kaveri's add-on side."""
    base, now, new = ({k: v.float() for k, v in s.items() if v.is_floating_point()} for s in parts())
    native = {k: (base[k] + now[k]) / 2 for k in now}
    other = {k: (base[k] + now[k] + 0.75 * (new[k] - now[k])) / 2 for k in now}
    return native, other


def bert(sd):
    st = SentenceTransformer(str(NOW), device="cpu", local_files_only=True)
    st[0].auto_model.load_state_dict(sd, strict=False)
    return st[0].auto_model.to(DEV).eval().requires_grad_(False), st.tokenizer


def student(native, other, tok):
    out = {}

    def put(src, dst):
        d = other[src] - native[src]
        out[dst] = native[src]
        head, _, leaf = dst.rpartition(".")
        if d.ndim == 2:
            u, s, vh = torch.linalg.svd(d.to(DEV), full_matrices=False)
            r = s[:RANK].sqrt()
            out[f"{head}.addon_up"], out[f"{head}.addon_down"] = (u[:, :RANK] * r).cpu(), (r[:, None] * vh[:RANK]).cpu()
        else:
            out[f"{head}.addon_{leaf}"] = d

    put("embeddings.word_embeddings.weight", "words.weight")
    put("embeddings.position_embeddings.weight", "positions.weight")
    seg = "embeddings.token_type_embeddings.weight"
    out["segment"], out["addon_segment"] = native[seg][0], (other[seg] - native[seg])[0]
    for v in ("weight", "bias"):
        put(f"embeddings.LayerNorm.{v}", f"norm.{v}")
        for i, j in enumerate(KEEP):
            for src, dst in NAMES.items():
                put(f"encoder.layer.{j}.{src}.{v}", f"layers.{i}.{dst}.{v}")
    out["indic_tokens"] = torch.tensor([bool(INDIC.search(t)) for t in tok.convert_ids_to_tokens(range(65536))])
    m = KaveriModel(KaveriConfig(num_hidden_layers=len(KEEP), addon_rank=RANK))
    m.load_state_dict({k: v.clone().contiguous() for k, v in out.items()})
    return m.to(DEV)


def vec(m, x):
    x = {k: x[k].to(DEV, non_blocking=True) for k in ("input_ids", "attention_mask")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = m(**x).last_hidden_state
    a = x["attention_mask"].unsqueeze(-1)
    return F.normalize((h.float() * a).sum(1) / a.sum(1), dim=1)


class Batches(torch.utils.data.Dataset):
    def __init__(self, tok, epochs, seed=42):
        self.tok, self.jobs = tok, []
        rng = random.Random(seed)
        lab, small = load(RUN / "data.json"), {x: load(Path(f"data/small/{x}.json")) for x in LANGS}
        al = load(RUN / "aligned.json")["train"]
        en = [r["q"] for r in lab["en"]["train"]] + [r["d"] for r in lab["en"]["train"]] + [r["en"][0] for r in al] + list({r["en"][1] for r in al})
        for _ in range(epochs):
            for x in LANGS:
                t = small[x]["passages"] + small[x]["sentences"]
                self.cut("native", rng.sample(t, len(t)), 96)
                self.cut("roman", rng.sample(small[x]["roman"], len(small[x]["roman"])), 96)
            self.cut("english", rng.sample(en, len(en)), 96)
            for x in ("kn", "hi"):
                r = [[a[x][0], a[f"{x}_latin"], a[x][1], x] for a in al if x in a]
                self.cut("pairs", rng.sample(r, len(r)), 32)
            r = [[a["q"], "", a["d"], "en"] for a in lab["en"]["train"]]
            self.cut("pairs", rng.sample(r, len(r)), 32)
        rng.shuffle(self.jobs)

    def cut(self, kind, rows, n):
        self.jobs += [(kind, rows[i:i + n]) for i in range(0, len(rows) - n + 1, n)]

    def __len__(self):
        return len(self.jobs)

    def tokens(self, t, n):
        return dict(self.tok(t, return_tensors="pt", padding=True, truncation=True, max_length=n))

    def __getitem__(self, i):
        kind, rows = self.jobs[i]
        rng = random.Random(i)
        if kind == "pairs":
            q = ["query: " + r[0] for r in rows]
            if rows[0][3] != "en":
                q += ["query: " + casual(r[1], rng, r[3] == "hi") for r in rows]
            return kind, self.tokens(q, 64), self.tokens(["passage: " + r[2] for r in rows], 192)
        p = [rng.choice(("query: ", "passage: ")) for _ in rows]
        if kind == "roman":
            return kind, self.tokens([a + r[1] for a, r in zip(p, rows)], 128), self.tokens([a + r[0] for a, r in zip(p, rows)], 128)
        x = self.tokens([a + r for a, r in zip(p, rows)], 160)
        return kind, x, x


def copy_loss(z, want):
    s, t = 20 * z @ z.T, 20 * want @ want.T
    off = ~torch.eye(len(z), dtype=torch.bool, device=z.device)
    s, t = s[off].view(len(z), -1), t[off].view(len(z), -1)
    return 5 * (1 - (z * want).sum(1)).mean() + F.kl_div(s.log_softmax(1), t.softmax(1), reduction="batchmean")


class Encoder:
    def __init__(self, m, tok):
        self.m, self.tok = m, tok

    @torch.no_grad()
    def encode(self, texts, query, length=None):
        texts = [("query: " if query else "passage: ") + t for t in texts]
        order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), np.zeros((len(texts), 384), np.float32)
        for s in range(0, len(order), 128):
            b = order[s:s + 128]
            x = self.tok([texts[i] for i in b], return_tensors="pt", padding=True, truncation=True, max_length=length or (64 if query else 192))
            out[b] = vec(self.m, x).cpu().numpy()
        return out


def check(m, full, tok, rows, en):
    m.eval()
    a, b = Encoder(m, tok), Encoder(full, tok)
    match = [float((a.encode(h, False, 160) * b.encode(h, False, 160)).sum(1).mean()) for h in (load(Path(f"data/small/{x}.json"))["held"][100:300] for x in LANGS)]
    d = {k: round(100 * v, 1) for k, v in dev(a, rows, en).items()}
    m.train()
    return {"match": round(float(np.mean(match)), 4), "worst": round(min(match), 4), **d}


def export(m, out):
    src = Path("release/Kaveri")
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("onnx", "__pycache__", "README.md", "CREDITS.md", "model.safetensors"))
    c = json.loads((src / "config.json").read_text()) | {"num_hidden_layers": len(KEEP), "addon_rank": RANK}
    (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
    save_file({k: v.detach().cpu().contiguous().clone() for k, v in m.state_dict().items()}, out / "model.safetensors", metadata={"format": "pt"})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--tag", default="small")
    a = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(2)
    nat, oth = teachers()
    full, tok = bert(nat)
    side, _ = bert(oth)
    m = student(nat, oth, tok).train()
    n = {k: v.numel() for k, v in m.named_parameters()}
    words = sum(v for k, v in n.items() if k.startswith("words."))
    print(f"parameters {sum(n.values()):,} active {sum(n.values()) - words:,}", flush=True)
    rows, en = load(RUN / "aligned.json")["dev"], load(RUN / "data.json")["en"]["dev"]
    data = Batches(tok, a.epochs)
    total = min(a.max_steps or len(data), len(data))
    log = [{"step": 0} | check(m, full, tok, rows, en)]
    f = Encoder(full, tok)
    print("full model", {k: round(100 * v, 1) for k, v in dev(f, rows, en).items()}, "\nstart", log[0], "steps", total, flush=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0, weight_decay=0.01, fused=True)
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, range(total)), batch_size=None, num_workers=3, prefetch_factor=8, pin_memory=True)
    t, sums = time.time(), {}
    for step, (kind, x, y) in enumerate(loader, 1):
        lr = a.lr * min(step / (0.05 * total), 0.5 * (1 + math.cos(math.pi * step / total)) + 0.01)
        for g in opt.param_groups:
            g["lr"] = lr
        z = vec(m, x)
        if kind == "pairs":
            d = vec(m, y)
            q = z.view(-1, len(d), z.shape[1])
            gold = torch.arange(len(d), device=DEV)
            loss = sum(F.cross_entropy(20 * v @ d.T, gold) for v in q) / len(q) + copy_loss(d, target(full, side, y))
            if len(q) == 2:
                loss = loss + 2 * (1 - (q[1] * q[0].detach()).sum(1)).mean()
        else:
            loss = copy_loss(z, target(full, side, y, kind))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sums.setdefault(kind, []).append(loss.item())
        if step % 200 == 0 or step == total:
            print(step, {k: round(float(np.mean(v)), 3) for k, v in sums.items()}, "s/step", round((time.time() - t) / step, 3), flush=True)
            sums = {}
        if step % max(1, total // 4) == 0 or step == total:
            log.append({"step": step} | check(m, full, tok, rows, en))
            print("dev", log[-1], flush=True)
            export(m, RUN / a.tag / "Kaveri")
    write(RUN / a.tag / "summary.json", vars(a) | {"keep": KEEP, "rank": RANK, "steps": total, "seconds": time.time() - t, "log": log})
    print("TRAINED", flush=True)


@torch.no_grad()
def target(full, side, y, kind=None):
    if kind == "english":
        return vec(side, y)
    if kind:
        return vec(full, y)
    return vec(full, y) if bool(target.indic.to(DEV)[y["input_ids"].to(DEV)].any()) else vec(side, y)


def setup():
    tok = SentenceTransformer(str(NOW), device="cpu", local_files_only=True).tokenizer
    target.indic = torch.tensor([bool(INDIC.search(t)) for t in tok.convert_ids_to_tokens(range(65536))])


if __name__ == "__main__":
    setup()
    main()
