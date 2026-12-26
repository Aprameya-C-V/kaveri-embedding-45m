"""Kaveri plus a small sound channel that reads both scripts the same way.

Each word is turned into a sound key, split into short pieces and hashed into a
small table. The word's sound vector is added to its token embeddings. The output
layer starts at zero, so an untrained channel leaves Kaveri unchanged.
"""

import re
import zlib

import torch
import torch.nn.functional as F
from torch import nn

from sound import grams

PREFIX = re.compile(r"^(query|passage): ")


class SoundKaveri(nn.Module):
    def __init__(self, st, buckets=32768, width=128, use_sound=True):
        super().__init__()
        self.tokenizer, self.encoder = st.tokenizer, st[0].auto_model
        hidden = self.encoder.config.hidden_size
        self.buckets, self.use_sound = buckets, use_sound
        self.table = nn.EmbeddingBag(buckets, width, mode="mean")
        self.mix = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        self.memo = {}

    def ids(self, word):
        if word not in self.memo:
            self.memo[word] = [zlib.crc32(g.encode()) % self.buckets for g in grams(word)]
        return self.memo[word]

    def prepare(self, texts, length):
        t = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=length, return_offsets_mapping=True)
        where = torch.zeros(t["input_ids"].shape, dtype=torch.long)  # word 0 means no sound
        flat, starts = [], []
        for row, text in enumerate(texts):
            skip = PREFIX.match(text)
            base = skip.end() if skip else 0
            owner = {}
            for m in re.finditer(r"\S+", text[base:]):
                pieces = self.ids(m.group())
                starts.append(len(flat))
                flat += pieces
                owner.update(dict.fromkeys(range(base + m.start(), base + m.end()), len(starts)))
            for col, (a, b) in enumerate(t["offset_mapping"][row].tolist()):
                if b > a:
                    where[row, col] = owner.get(b - 1, 0)
        return {"input_ids": t["input_ids"], "attention_mask": t["attention_mask"], "where": where,
                "flat": torch.tensor(flat, dtype=torch.long), "starts": torch.tensor(starts, dtype=torch.long)}

    def forward(self, x):
        dev = self.table.weight.device
        x = {k: v.to(dev) for k, v in x.items()}
        base = self.encoder.embeddings.word_embeddings(x["input_ids"])
        if self.use_sound:
            sound = self.mix(self.table(x["flat"], x["starts"]))
            sound = torch.cat([sound.new_zeros(1, sound.shape[1]), sound])
            base = base + sound[x["where"]].to(base.dtype)
        h = self.encoder(inputs_embeds=base, attention_mask=x["attention_mask"]).last_hidden_state
        m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
        return F.normalize(((h * m).sum(1) / m.sum(1)).float(), dim=1)
