"""Load every MTEB Indic task and save its texts, so none of them can enter training."""

import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import mteb

warnings.filterwarnings("ignore")
OUT = Path("data/indic-tasks")


def norm(t):
    return re.sub(r"\s+", " ", t).strip().lower()


def digest(t):
    return hashlib.blake2b(norm(t).encode(), digest_size=8).hexdigest()


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for v in o.values():
            yield from strings(v)
    elif hasattr(o, "column_names") and not isinstance(o.column_names, dict):
        for c in o.column_names:
            if "id" not in c.lower():
                for v in o[c]:
                    yield from strings(v)
    elif isinstance(o, (list, tuple)) or type(o).__name__ == "Column":
        for v in o:
            yield from strings(v)


def main():
    part, of = map(int, sys.argv[1].split("/"))
    OUT.mkdir(parents=True, exist_ok=True)
    for t in list(mteb.get_benchmark("MTEB(Indic)").tasks)[part::of]:
        name = t.metadata.name
        if (OUT / f"{name}.json").exists():
            continue
        try:
            t.load_data()
            seen = {digest(s) for s in strings(t.dataset) if len(s) >= 20}
            (OUT / f"{name}.json").write_text(json.dumps(sorted(seen)))
            print("TASK", name, len(seen), flush=True)
        except Exception as e:
            print("FAILED", name, repr(e)[:200], flush=True)
        t.dataset = None


if __name__ == "__main__":
    main()
