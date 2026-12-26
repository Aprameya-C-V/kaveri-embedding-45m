"""Estimate an MTEB Indic Elo from the seven task-type averages, using the board the user pasted."""

import json
import re
import sys
from pathlib import Path

import numpy as np

TYPES = ["Bitext", "Class.", "Clust.", "PairClass.", "Rerank", "Retr.", "STS"]


def board(text):
    rows = []
    for m in re.finditer(r"\n([\w.-]+/[\w.-]+)( Pareto)?\s+([\d.]+[MB]|—)\s+(\d+%|⚠️ NA)\s+([\d,]{3,6})\s+((?:-?[\d.]+\s+){6}-?[\d.]+)", text):
        rows.append((m[1], bool(m[2]), float(m[5].replace(",", "")), [float(x) for x in m[6].split()]))
    return rows


def estimate(v, x=None, y=None):
    """Average Elo of the five board models with the closest scores, corrected by a linear fit."""
    if x is None:
        rows = json.loads(Path("data/mteb-indic-board.json").read_text())
        x, y = np.array([r[3] for r in rows]), np.array([r[2] for r in rows])
    v, s = np.asarray(v), x.std(0)
    a = np.c_[x / s, np.ones(len(x))]
    w = np.linalg.solve(a.T @ a + np.eye(8) * 0.1, a.T @ y)
    near = np.argsort((((x - v) / s) ** 2).sum(1))[:5]
    return np.r_[v / s, 1] @ w + np.mean([y[i] - np.r_[x[i] / s, 1] @ w for i in near])


def main():
    rows = json.loads(Path("data/mteb-indic-board.json").read_text())
    x, y = np.array([r[3] for r in rows]), np.array([r[2] for r in rows])

    strong = [i for i in range(len(x)) if y[i] > 1000]
    err = [estimate(x[i], np.delete(x, i, 0), np.delete(y, i)) - y[i] for i in strong]
    print("board models", len(rows), "| leave-one-out error for models above 1000: mean abs", round(np.mean(np.abs(err))), "90% within", round(np.quantile(np.abs(err), .9)))
    if len(sys.argv) > 1:
        v = np.array(json.loads(sys.argv[1]))
        print("estimate", round(estimate(v)))


if __name__ == "__main__":
    main()
