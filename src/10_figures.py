"""Figures for the README and video (static PNGs in figures/).
  fig1_conditions.png   kappa, over-ideal F1 and within-breed ranking per condition, 95% bootstrap CIs, breed floor
  fig2_coat_bias.png    mean prediction minus my label, by coat (the fluff test)
  fig3_lora_curves.png  validation kappa by epoch for the 3 LoRA seeds
  fig4_examples.png     6 test photos (random within score bands) with my label and each model's score
    python src/10_figures.py
"""
import random
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from common import RESULTS, ROOT, load_dataset, metrics, read_csv, spearman  # noqa: E402

FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
CLIP_C, VLM_C, FLOOR_C = "#257de0", "#f47230", "#666666"   # validated categorical slots 1-2 + neutral
COAT_C = {"long": "#257de0", "short": "#f47230", "hairless": "#00b894"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

CONDS = [  # (file stem, label, family)
    ("baseline_breed", "Breed average (floor)", "floor"),
    ("c1a_clip_chubby_skinny", "1a  CLIP zero-shot: chubby vs. skinny", "clip"),
    ("c1b_clip_bcs_levels", "1b  CLIP zero-shot: one prompt per score", "clip"),
    ("c2_clip_probe", "2   CLIP + linear probe", "clip"),
    ("c3_score_first", "3   VLM zero-shot, score first", "vlm"),
    ("c3_reason_first", "3   VLM zero-shot, reason first", "vlm"),
    ("c4_vlm_lora_s0", "4   VLM + LoRA, seed 0", "vlm"),
    ("c4_vlm_lora_s1", "4   VLM + LoRA, seed 1", "vlm"),
    ("c4_vlm_lora_s2", "4   VLM + LoRA, seed 2", "vlm"),
]
COLOR = {"floor": FLOOR_C, "clip": CLIP_C, "vlm": VLM_C}

data = load_dataset()
rows = {r["image_id"]: r for r in data}
test = sorted(i for i, r in rows.items() if r["split"] == "test")
_b = defaultdict(list)
for r in data:
    if r["split"] in ("train", "val"):
        _b[r["breed"]].append(r["bcs"])
BREED_MEAN = {b: sum(v) / len(v) for b, v in _b.items()}


def preds(stem):
    p = {q["image_id"]: q for q in read_csv(RESULTS / f"preds_{stem}.csv")}
    pr = [int(p[i]["pred"]) for i in test]
    sc = [float(p[i]["score"]) if p[i]["score"] != "" else float(p[i]["pred"]) for i in test]
    return pr, sc


def within(idx, sc):
    by = defaultdict(list)
    for k in idx:
        by[rows[test[k]]["breed"]].append(sc[k])
    sm = {b: sum(v) / len(v) for b, v in by.items()}
    yr = [rows[test[k]]["bcs"] - BREED_MEAN[rows[test[k]]["breed"]] for k in idx]
    pr = [round(sc[k] - sm[rows[test[k]]["breed"]], 9) for k in idx]
    return spearman(yr, pr)


def boot(fn, n=len(test), B=1000, seed=0):
    rng = random.Random(seed)
    v = sorted(fn([rng.randrange(n) for _ in range(n)]) for _ in range(B))
    return v[25], v[974]


y = [rows[i]["bcs"] for i in test]
stats = []
for stem, label, fam in CONDS:
    pr, sc = preds(stem)
    full = list(range(len(test)))
    k = metrics(y, pr)
    stats.append({"label": label, "fam": fam,
                  "qwk": (k["qwk"], *boot(lambda ix: metrics([y[j] for j in ix], [pr[j] for j in ix])["qwk"])),
                  "over_f1": (k["over_f1"], *boot(lambda ix: metrics([y[j] for j in ix], [pr[j] for j in ix])["over_f1"])),
                  "within": (within(full, sc), *boot(lambda ix: within(ix, sc)))})

# ---------- fig 1: three metrics, small multiples ----------
fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.9), sharey=True, gridspec_kw={"wspace": 0.08})
ypos = list(range(len(stats)))[::-1]
panels = [("qwk", "Agreement with my labels\n(quadratic weighted kappa)", stats[0]["qwk"][0], (-0.25, 0.85)),
          ("over_f1", "Catching heavier cats\n(over-ideal F1, BCS 6 or higher)", stats[0]["over_f1"][0], (-0.05, 1.0)),
          ("within", "Ranking cats within a breed\n(Spearman, breed effect removed)", 0.0, (-0.5, 0.7))]
for ax, (key, title, ref, xlim) in zip(axes, panels):
    ax.axvline(ref, color=FLOOR_C, lw=1.2, ls=(0, (4, 3)), zorder=1)
    for yy, s in zip(ypos, stats):
        v, lo, hi = s[key]
        if key == "within" and s["fam"] == "floor":
            continue  # breed average is constant within a breed: no ranking to show
        ax.plot([lo, hi], [yy, yy], color=COLOR[s["fam"]], lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(v, yy, "o", ms=7.5, color=COLOR[s["fam"]], mec="white", mew=1.5, zorder=3)
    ax.set_xlim(*xlim)
    ax.set_title(title, fontsize=10.5, color=INK, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
axes[0].text(stats[0]["qwk"][0] + 0.02, len(stats) - 0.35, "breed average", color=INK2, fontsize=9)
axes[1].text(stats[0]["over_f1"][0] + 0.02, len(stats) - 0.35, "breed average", color=INK2, fontsize=9)
axes[2].text(0.02, len(stats) - 0.35, "no signal", color=INK2, fontsize=9)
axes[0].set_yticks(ypos)
axes[0].set_yticklabels([s["label"] for s in stats])
axes[0].set_ylim(-0.7, len(stats) - 0.1)
handles = [plt.Line2D([], [], marker="o", ls="", ms=7.5, color=c, mec="white", mew=1.5) for c in (FLOOR_C, CLIP_C, VLM_C)]
fig.legend(handles, ["Floor", "CLIP (contrastive)", "Qwen3-VL-4B (generative)"], loc="upper left",
           bbox_to_anchor=(0.01, 1.03), ncol=3, frameon=False, fontsize=10)
fig.suptitle("LoRA rescues the generative model, but no condition clearly beats guessing from breed",
             x=0.01, y=1.11, ha="left", fontsize=13.5, fontweight="bold")
fig.text(0.01, -0.05, "98 held-out test photos. Dots: estimate; lines: 95% bootstrap interval (1,000 resamples).",
         color=INK2, fontsize=9)
fig.savefig(FIG / "fig1_conditions.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- fig 2: bias by coat ----------
show = [("baseline_breed", "Breed average (floor)"), ("c1a_clip_chubby_skinny", "1a  CLIP: chubby vs. skinny"),
        ("c2_clip_probe", "2   CLIP + linear probe"), ("c3_reason_first", "3   VLM zero-shot, reason first"),
        ("c4", "4   VLM + LoRA (mean of 3 seeds)")]
coats = ["long", "short", "hairless"]
fig, ax = plt.subplots(figsize=(9.5, 3.9))
for yy, (stem, label) in zip(range(len(show))[::-1], show):
    stems = [f"c4_vlm_lora_s{s}" for s in range(3)] if stem == "c4" else [stem]
    for j, coat in enumerate(coats):
        idx = [k for k, i in enumerate(test) if rows[i]["coat"] == coat]
        bias = []
        for st_ in stems:
            pr, _ = preds(st_)
            bias.append(sum(pr[k] for k in idx) / len(idx) - sum(y[k] for k in idx) / len(idx))
        b = sum(bias) / len(bias)
        ax.plot(b, yy + (j - 1) * 0.22, "o", ms=8, color=COAT_C[coat], mec="white", mew=1.5, zorder=3)
ax.axvline(0, color=FLOOR_C, lw=1.2, zorder=1)
ax.set_yticks(range(len(show))[::-1])
ax.set_yticklabels([s[1] for s in show])
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
ax.set_xlim(-1.1, 0.8)
ax.set_xlabel("Mean score minus my mean label (BCS points)   ←  leaner than me   ·   chonkier than me  →")
n = {c: sum(1 for i in test if rows[i]["coat"] == c) for c in coats}
handles = [plt.Line2D([], [], marker="o", ls="", ms=8, color=COAT_C[c], mec="white", mew=1.5) for c in coats]
ax.legend(handles, [f"{c} coat (n={n[c]})" for c in coats], loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3,
          frameon=False, fontsize=9.5)
fig.suptitle("Trained models copy my higher scores for long-haired cats;\nthe fur warning pushed the zero-shot VLM the other way",
             x=0.01, y=1.12, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, -0.07, "Test photos. My own labels average 5.57 for long-haired and 5.10 for short-haired cats. "
         "CLIP 1b and score-first VLM omitted (biased for every coat).", color=INK2, fontsize=9)
fig.savefig(FIG / "fig2_coat_bias.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- fig 3: LoRA validation curves ----------
hist = read_csv(RESULTS / "c4_history.csv")
fig, ax = plt.subplots(figsize=(6.8, 3.6))
seed_c = ["#257de0", "#f47230", "#00b894"]
import json  # noqa: E402
best = json.load(open(RESULTS / "c4_run.json"))["best_epochs"]
for s, c in zip(("0", "1", "2"), seed_c):
    h = [r for r in hist if r["seed"] == s]
    ep = [int(r["epoch"]) for r in h]
    q = [float(r["val_qwk"]) for r in h]
    ax.plot(ep, q, color=c, lw=2, zorder=2)
    be = int(best[s])
    ax.plot(be, q[ep.index(be)], "o", ms=9, color=c, mec="white", mew=2, zorder=3)
    ax.text(ep[-1] + 0.08, q[-1] + {"0": 0.025, "1": -0.02, "2": 0}[s], f"seed {s}", color=INK, fontsize=9.5, va="center")
ax.set_xticks([1, 2, 3, 4, 5])
ax.set_xlim(0.8, 5.6)
ax.set_ylim(0, 0.8)
ax.set_xlabel("Epoch")
ax.set_ylabel("Validation kappa (32 photos)")
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
fig.suptitle("Validation kappa climbs within two epochs; dots mark each seed's chosen epoch",
             x=0.01, y=1.02, ha="left", fontsize=11.5, fontweight="bold")
fig.text(0.01, -0.08, "Untrained model on the same test photos: kappa 0.07 (it answered 5 for 96 of 98).", color=INK2, fontsize=9)
fig.savefig(FIG / "fig3_lora_curves.png", bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------- fig 4: example photos ----------
rng = random.Random(0)
bands = [(3, 4, 1), (5, 5, 2), (6, 6, 2), (7, 9, 1)]
pick = []
for lo, hi, k in bands:
    pool = [i for i in test if lo <= rows[i]["bcs"] <= hi]
    pick += rng.sample(pool, min(k, len(pool)))
P = {stem: {q["image_id"]: q["pred"] for q in read_csv(RESULTS / f"preds_{stem}.csv")}
     for stem in ("baseline_breed", "c1a_clip_chubby_skinny", "c3_reason_first", "c4_vlm_lora_s0")}
fig, axes = plt.subplots(2, 3, figsize=(11, 7.4))
for ax, iid in zip(axes.flat, pick):
    im = Image.open(ROOT / rows[iid]["relpath"]).convert("RGB")
    im.thumbnail((600, 450))
    canvas = Image.new("RGB", (600, 450), "white")   # letterbox: same frame for every photo, nothing cropped
    canvas.paste(im, ((600 - im.width) // 2, (450 - im.height) // 2))
    ax.imshow(canvas)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"My label {rows[iid]['bcs']}   ·   {rows[iid]['coat']} coat", fontsize=10.5, loc="left", color=INK)
    ax.set_xlabel(f"Breed avg {P['baseline_breed'][iid]}  ·  CLIP 1a {P['c1a_clip_chubby_skinny'][iid]}\n"
                  f"VLM zero-shot {P['c3_reason_first'][iid]}  ·  LoRA (seed 0) {P['c4_vlm_lora_s0'][iid]}",
                  fontsize=9.5, color=INK2)
fig.suptitle("Six test photos, picked at random within score bands", x=0.01, y=0.995, ha="left",
             fontsize=13, fontweight="bold")
fig.text(0.01, 0.005, "Photos: Oxford-IIIT Pet Dataset (Parkhi et al., 2012), CC BY-SA 4.0; this figure is shared under "
         "the same license. Scores are 9-point BCS.", color=INK2, fontsize=8.5)
fig.tight_layout(rect=(0, 0.02, 1, 0.97))
fig.savefig(FIG / "fig4_examples.png", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Wrote", ", ".join(sorted(p.name for p in FIG.glob("fig*.png"))))
