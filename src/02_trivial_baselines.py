"""Floors every model has to beat (scored by src/09_evaluate.py):
  - baseline_constant: always predict the most common training score
  - baseline_breed: predict the training mean for the photo's breed (does a model just learn breed?)
    python3 src/02_trivial_baselines.py
"""
from collections import Counter, defaultdict

from common import load_dataset, write_preds

rows = load_dataset()
train = [r for r in rows if r["split"] in ("train", "val")]
test = [r for r in rows if r["split"] == "test"]
mode = Counter(r["bcs"] for r in train).most_common(1)[0][0]
by_breed = defaultdict(list)
for r in train:
    by_breed[r["breed"] or "own"].append(r["bcs"])
breed_mean = {b: sum(v) / len(v) for b, v in by_breed.items()}
write_preds("baseline_constant", test, [mode] * len(test))
scores = [breed_mean.get(r["breed"] or "own", mode) for r in test]
write_preds("baseline_breed", test, [round(s) for s in scores], scores)
print(f"Wrote results/preds_baseline_constant.csv (always {mode}) and results/preds_baseline_breed.csv")
