"""How consistent are my own labels? Compares the blind re-label of 50 photos (label_app.py --relabel 50)
with my first pass. This is the ceiling: no model can agree with my labels better than I agree with myself.
Writes results/relabel_agreement.csv.
    python3 src/12_relabel_agreement.py
"""
from collections import Counter

from common import DATA, RESULTS, metrics, metrics_ci, read_csv, write_csv

first = {r["image_id"]: r for r in read_csv(DATA / "labels.csv")}
second = {r["image_id"]: r for r in read_csv(DATA / "labels_relabel.csv")}
ids = [i for i in second if i in first]
both = [i for i in ids if second[i]["unscorable"] != "1" and second[i]["bcs"] and first[i]["bcs"]]
flipped = [i for i in ids if second[i]["unscorable"] == "1"]
y1 = [int(first[i]["bcs"]) for i in both]
y2 = [int(second[i]["bcs"]) for i in both]
m = metrics(y1, y2)
ci = metrics_ci(y1, y2, keys=("qwk", "mae"))
diff = Counter(b - a for a, b in zip(y1, y2))
row = {"n_relabeled": len(ids), "n_scored_both": len(both), "n_now_unscorable": len(flipped),
       "exact": round(m["exact"], 3), "within1": round(m["within1"], 3), "mae": round(m["mae"], 3),
       "qwk": round(m["qwk"], 3), "qwk_lo": round(ci["qwk_lo"], 3), "qwk_hi": round(ci["qwk_hi"], 3),
       "mean_shift": round(sum(b - a for a, b in zip(y1, y2)) / len(both), 3),
       "view_same": round(sum(first[i]["view"] == second[i]["view"] for i in both) / len(both), 3),
       "coat_same": round(sum(first[i]["coat"] == second[i]["coat"] for i in both) / len(both), 3)}
write_csv(RESULTS / "relabel_agreement.csv", [row], list(row.keys()))
print(f"Re-labeled {len(ids)} photos; {len(both)} scored both times ({len(flipped)} now marked unscorable).")
print(f"Exact agreement {m['exact']:.0%}, within one point {m['within1']:.0%}, MAE {m['mae']:.2f}")
print(f"Kappa with myself {m['qwk']:.2f} (95% CI {ci['qwk_lo']:.2f} to {ci['qwk_hi']:.2f})")
print(f"Second pass minus first: {dict(sorted(diff.items()))}  (mean shift {row['mean_shift']:+.2f})")
print(f"Same view {row['view_same']:.0%}, same coat {row['coat_same']:.0%}")
print("For comparison on the test set: breed floor kappa 0.52, LoRA 0.51-0.55.")
