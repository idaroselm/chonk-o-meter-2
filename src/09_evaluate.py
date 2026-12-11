"""Score every results/preds_*.csv on the test set: overall (with bootstrap 95% CIs), by coat and by view.

Two checks guard against the breed shortcut (breed alone reaches kappa ~0.5 here):
  rho_within  Spearman of (score - its breed mean on test) vs (label - breed's training mean): does the model
              rank cats correctly *within* a breed, i.e. read body shape rather than breed?
  dkappa_vs_breed  paired-bootstrap difference in kappa against the breed-mean floor.
Writes results/test_metrics.csv, results/test_metrics_by_coat.csv, results/test_metrics_by_view.csv.
    python3 src/09_evaluate.py
"""
import random
from collections import defaultdict

from common import RESULTS, load_dataset, metrics, metrics_ci, read_csv, spearman, write_csv

ORDER = ["baseline_constant", "baseline_breed", "c1a_clip_chubby_skinny", "c1b_clip_bcs_levels", "c2_clip_probe",
         "c3_score_first", "c3_reason_first", "c4_vlm_lora_s0", "c4_vlm_lora_s1", "c4_vlm_lora_s2",
         "c3_vlm_zeroshot", "c4_vlm_lora", "c5_vlm_distill"]
data = load_dataset()
rows = {r["image_id"]: r for r in data if r["split"] == "test"}
_b = defaultdict(list)
for r in data:
    if r["split"] in ("train", "val"):
        _b[r["breed"] or "own"].append(r["bcs"])
BREED_MEAN = {b: sum(v) / len(v) for b, v in _b.items()}
breed_file = RESULTS / "preds_baseline_breed.csv"
BREED_PRED = {p["image_id"]: int(p["pred"]) for p in read_csv(breed_file)} if breed_file.exists() else {}


def within_breed_rho(ids, raw):
    by = defaultdict(list)
    for i, s in zip(ids, raw):
        by[rows[i]["breed"] or "own"].append(s)
    smean = {b: sum(v) / len(v) for b, v in by.items()}
    yr = [rows[i]["bcs"] - BREED_MEAN.get(rows[i]["breed"] or "own", 5) for i in ids]
    pr = [round(s - smean[rows[i]["breed"] or "own"], 9) for i, s in zip(ids, raw)]  # round: float noise is not signal
    return spearman(yr, pr)


def paired_dkappa(y, p, q, n_boot=1000, seed=2):
    rng = random.Random(seed)
    d = []
    for _ in range(n_boot):
        idx = [rng.randrange(len(y)) for _ in y]
        yy = [y[k] for k in idx]
        d.append(metrics(yy, [p[k] for k in idx])["qwk"] - metrics(yy, [q[k] for k in idx])["qwk"])
    d.sort()
    return metrics(y, p)["qwk"] - metrics(y, q)["qwk"], d[int(0.025 * n_boot)], d[int(0.975 * n_boot) - 1]
files = sorted(RESULTS.glob("preds_*.csv"), key=lambda f: (ORDER.index(f.stem[6:]) if f.stem[6:] in ORDER else 99, f.stem))
overall, by_coat, by_view = [], [], []
fmt = lambda v: round(v, 3) if isinstance(v, float) else v
print(f"{'condition':26} {'kappa (95% CI)':>22} {'over-F1 (95% CI)':>22} {'MAE':>6} {'exact':>6} {'rho':>6} "
      f"{'within':>7}  {'kappa vs breed (95% CI)':>24}")
for f in files:
    name = f.stem[6:]
    preds = {p["image_id"]: p for p in read_csv(f)}
    ids = [i for i in rows if i in preds]
    y = [rows[i]["bcs"] for i in ids]
    p = [int(preds[i]["pred"]) for i in ids]
    raw = [float(preds[i]["score"]) if preds[i]["score"] != "" else int(preds[i]["pred"]) for i in ids]
    m = metrics(y, p)
    m["spearman"] = spearman(y, raw)  # raw score where a condition has one
    ci = metrics_ci(y, p)
    m["rho_within"] = within_breed_rho(ids, raw)
    if BREED_PRED and name != "baseline_breed":
        m["dkappa_vs_breed"], ci["dkappa_lo"], ci["dkappa_hi"] = paired_dkappa(y, p, [BREED_PRED[i] for i in ids])
        vs = f"{m['dkappa_vs_breed']:+.3f} ({ci['dkappa_lo']:+.2f} to {ci['dkappa_hi']:+.2f})"
    else:
        m["dkappa_vs_breed"], ci["dkappa_lo"], ci["dkappa_hi"] = "", "", ""
        vs = ""
    overall.append({"condition": name, **{k: fmt(v) for k, v in {**m, **ci}.items()}})
    print(f"{name:26} {m['qwk']:6.3f} ({ci['qwk_lo']:.2f} to {ci['qwk_hi']:.2f})   {m['over_f1']:6.3f} "
          f"({ci['over_f1_lo']:.2f} to {ci['over_f1_hi']:.2f}) {m['mae']:6.2f} {m['exact']:6.2f} {m['spearman']:6.2f} "
          f"{m['rho_within']:7.2f}  {vs:>24}")
    for field, bucket in (("coat", by_coat), ("view", by_view)):
        for g in sorted({rows[i][field] for i in ids}):
            sub = [k for k, i in enumerate(ids) if rows[i][field] == g]
            if len(sub) < 5:
                continue
            ys, ps = [y[k] for k in sub], [p[k] for k in sub]
            mg = metrics(ys, ps)
            bucket.append({"condition": name, field: g, "mean_label": fmt(sum(ys) / len(ys)),
                           "mean_pred": fmt(sum(ps) / len(ps)), **{k: fmt(v) for k, v in mg.items()}})
for path, data in (("test_metrics.csv", overall), ("test_metrics_by_coat.csv", by_coat), ("test_metrics_by_view.csv", by_view)):
    write_csv(RESULTS / path, data, list(data[0].keys()))
print("\nBy coat (mean label vs. mean prediction; positive bias = scores cats chonkier than I did):")
for r in by_coat:
    print(f"  {r['condition']:26} {r['coat']:9} n={r['n']:3}  label {r['mean_label']:.2f}  pred {r['mean_pred']:.2f}  "
          f"bias {r['mean_pred'] - r['mean_label']:+.2f}  MAE {r['mae']:.2f}")
