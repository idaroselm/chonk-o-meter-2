"""Split scorable labeled photos into train / val / test (60 / 10 / 30), stratified by coat x BCS band.

Writes data/splits.csv. Fixed seed, so the test set never changes once made.
    python3 src/01_build_splits.py
"""
import random
from collections import Counter, defaultdict

from common import DATA, band, load_dataset, write_csv

SEED = 2026
rows = load_dataset()
strata = defaultdict(list)
for r in rows:
    strata[(r["coat"], band(r["bcs"]))].append(r["image_id"])
rng = random.Random(SEED)
out = []
for key in sorted(strata):
    ids = sorted(strata[key])
    rng.shuffle(ids)
    n_test = round(len(ids) * 0.30)
    n_val = round(len(ids) * 0.10)
    for i, iid in enumerate(ids):
        out.append({"image_id": iid, "split": "test" if i < n_test else ("val" if i < n_test + n_val else "train")})
write_csv(DATA / "splits.csv", sorted(out, key=lambda r: r["image_id"]), ["image_id", "split"])
split = {r["image_id"]: r["split"] for r in out}
print("photos per split:", dict(Counter(split.values())))
for s in ("train", "val", "test"):
    sub = [r for r in rows if split[r["image_id"]] == s]
    print(f"  {s:5} BCS {dict(sorted(Counter(r['bcs'] for r in sub).items()))}  coat {dict(Counter(r['coat'] for r in sub))}")
