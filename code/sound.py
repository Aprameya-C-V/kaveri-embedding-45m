"""One spelling-tolerant sound key for Indic scripts and their English-letter forms.

Indic Unicode blocks share one layout, so a single small table covers Devanagari,
Kannada, Tamil and their relatives. The key drops what casual typists drop:
vowel length, aspiration, retroflex marks and doubled letters.
"""

import re
import unicodedata

CONS = dict(zip(range(0x15, 0x3A), (
    "k k g g n c c j j n t t d d n t t d d n n p p b b m y r r l l l v s s s h").split()))
VOWEL = {0x05: "a", 0x06: "a", 0x07: "i", 0x08: "i", 0x09: "u", 0x0A: "u", 0x0B: "ru", 0x0D: "e",
         0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o", 0x13: "o", 0x14: "au"}
SIGN = {0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "u", 0x43: "ru", 0x45: "e", 0x46: "e",
        0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o", 0x4C: "au"}
NUKTA = {0x58: "k", 0x59: "k", 0x5A: "g", 0x5B: "j", 0x5C: "d", 0x5D: "d", 0x5E: "p", 0x5F: "y"}
LATIN = [("ksh", "ks"), ("chh", "c"), ("ch", "c"), ("sh", "s"), ("ph", "p"), ("f", "p"), ("w", "v"),
         ("z", "j"), ("q", "k"), ("x", "ks"), ("ee", "i"), ("oo", "u"), ("ou", "au")]


def to_latin(word):
    """Indic letters to plain Latin sounds. Other characters pass through."""
    out, pending = [], False
    for ch in word:
        c = ord(ch)
        if not 0x0900 <= c < 0x0D80:
            if pending:
                out.append("a")
            pending = False
            out.append(ch)
            continue
        k = c & 0x7F
        if k in CONS or k in NUKTA:
            if pending:
                out.append("a")
            out.append(CONS.get(k) or NUKTA[k])
            pending = True
        elif k in SIGN:
            out.append(SIGN[k])
            pending = False
        elif k == 0x4D:
            pending = False
        elif k in VOWEL:
            if pending:
                out.append("a")
            out.append(VOWEL[k])
            pending = False
        elif k in (0x01, 0x02):
            out.append("an" if pending else "n")
            pending = False
        elif 0x66 <= k <= 0x6F:
            if pending:
                out.append("a")
            out.append(str(k - 0x66))
            pending = False
    return "".join(out) + ("a" if pending else "")


def key(word):
    w = to_latin(unicodedata.normalize("NFC", word)).lower()
    w = "".join(c for c in unicodedata.normalize("NFD", w) if c.isalnum() and c.isascii())
    for a, b in LATIN:
        w = w.replace(a, b)
    w = re.sub(r"(?<=[kgcjtdpbs])h", "", w)  # aspiration
    w = re.sub(r"m(?=[^aeiou])|m$", "n", w)  # nasal before a consonant
    w = re.sub(r"(.)\1+", r"\1", w)
    return re.sub(r"(?<=[^aeiou])a$", "", w) or w  # final short a is often not typed


def grams(word):
    k = f"<{key(word)}>"
    return [k] + [k[i : i + n] for n in (2, 3, 4) for i in range(len(k) - n + 1)]
