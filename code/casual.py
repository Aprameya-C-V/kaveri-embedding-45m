"""Vary tool-made English-letter spellings the way casual typists do."""

import re


def casual(text, rng, hindi=False):
    loose = rng.random() < 0.7  # habits are per person, so choose them per question
    w = rng.random() < 0.2

    def vowel(m):
        v = m[0]
        return v[0] if loose else {"ii": "ee", "uu": "oo"}.get(v, v)

    out = []
    for t in text.split():
        t = re.sub(r"c(?!h)", "ch", t)
        t = re.sub(r"aa|ii|uu", vowel, t)
        t = re.sub(r"mm(?=[^aeiou]|$)", "n", t)
        t = re.sub(r"([b-df-hj-np-tv-z])\1", lambda m: m[1] if rng.random() < 0.8 else m[0], t)
        if hindi and rng.random() < 0.7:
            t = re.sub(r"(?<=[aeiou][^aeiou\W])a(?=[^aeiou\W]h?[aeiou])", "", t)
        out.append(t.replace("v", "w") if w else t)
    return " ".join(out)
