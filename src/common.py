"""Shared paths, data loading and metrics (standard library only)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def load_dataset():
    """Scorable labeled photos joined with the manifest and split: list of dicts."""
    meta = {r["image_id"]: r for r in read_csv(DATA / "manifest.csv")}
    split = {r["image_id"]: r["split"] for r in read_csv(DATA / "splits.csv")} if (DATA / "splits.csv").exists() else {}
    rows = []
    for r in read_csv(DATA / "labels.csv"):
        if r["unscorable"] == "1" or not r["bcs"]:
            continue
        m = meta[r["image_id"]]
        rows.append({"image_id": r["image_id"], "bcs": int(r["bcs"]), "view": r["view"], "coat": r["coat"],
                     "breed": m["breed"], "relpath": m["relpath"], "split": split.get(r["image_id"], "")})
    return rows


def band(bcs):
    """WSAVA groups: under ideal (1-3), ideal (4-5), over ideal (6-9)."""
    return "under" if bcs <= 3 else ("ideal" if bcs <= 5 else "over")


def qwk(y, p, lo=1, hi=9):
    """Quadratic weighted Cohen's kappa for integer ratings."""
    k = hi - lo + 1
    n = len(y)
    obs = [[0] * k for _ in range(k)]
    for a, b in zip(y, p):
        obs[a - lo][b - lo] += 1
    ha = [sum(row) for row in obs]
    hb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    num = den = 0.0
    for i in range(k):
        for j in range(k):
            w = (i - j) ** 2 / (k - 1) ** 2
            num += w * obs[i][j]
            den += w * ha[i] * hb[j] / n
    return 1 - num / den if den else 0.0


def spearman(y, p):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    ry, rp = ranks(y), ranks(p)
    my, mp = sum(ry) / len(ry), sum(rp) / len(rp)
    cov = sum((a - my) * (b - mp) for a, b in zip(ry, rp))
    vy = sum((a - my) ** 2 for a in ry) ** 0.5
    vp = sum((b - mp) ** 2 for b in rp) ** 0.5
    return cov / (vy * vp) if vy and vp else 0.0


def metrics(y, p):
    """y, p: integer BCS lists. Over-ideal = BCS >= 6 (the 'chonk' call)."""
    n = len(y)
    over_t = [a >= 6 for a in y]
    over_p = [b >= 6 for b in p]
    tp = sum(a and b for a, b in zip(over_t, over_p))
    prec = tp / sum(over_p) if sum(over_p) else 0.0
    rec = tp / sum(over_t) if sum(over_t) else 0.0
    return {"n": n,
            "mae": sum(abs(a - b) for a, b in zip(y, p)) / n,
            "exact": sum(a == b for a, b in zip(y, p)) / n,
            "within1": sum(abs(a - b) <= 1 for a, b in zip(y, p)) / n,
            "qwk": qwk(y, p),
            "spearman": spearman(y, p),
            "over_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}


def metrics_ci(y, p, keys=("qwk", "over_f1", "mae"), n_boot=1000, seed=0):
    """Percentile bootstrap 95% CI over test photos for the given metric keys."""
    import random
    rng = random.Random(seed)
    n = len(y)
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        m = metrics([y[i] for i in idx], [p[i] for i in idx])
        for k in keys:
            draws[k].append(m[k])
    out = {}
    for k in keys:
        v = sorted(draws[k])
        out[k + "_lo"] = v[int(0.025 * n_boot)]
        out[k + "_hi"] = v[int(0.975 * n_boot) - 1]
    return out


def write_preds(name, rows, preds, scores=None):
    """One file per condition: results/preds_<name>.csv with image_id, pred (1-9) and an optional raw score."""
    out = [{"image_id": r["image_id"], "pred": int(p), "score": "" if scores is None else round(float(s), 4)}
           for r, p, s in zip(rows, preds, scores if scores is not None else [None] * len(rows))]
    write_csv(RESULTS / f"preds_{name}.csv", out, ["image_id", "pred", "score"])
