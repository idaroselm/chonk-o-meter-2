"""Conditions 1 and 2: CLIP ViT-B/32 (OpenAI weights), zero-shot and with a trained linear head.

  c1a_clip_chubby_skinny  zero-shot: whole photo vs. 3 "chubby" and 3 "skinny" prompts -> chonk score 0-100.
                          The score has no BCS units, so it is mapped to 1-9 by matching the training label
                          distribution (quantile mapping, fit on train+val only). Spearman uses the raw score.
  c1b_clip_bcs_levels     zero-shot: one prompt per BCS level; prediction = probability-weighted level. No fitting.
  c2_clip_probe           ridge regression on the image embedding (alpha by cross-validation on train+val).
                          Plain rounding squeezes regression outputs toward the mean (almost everything -> 5),
                          so scores are mapped to 1-9 with the same quantile mapping as c1a, fit on
                          out-of-fold predictions so the test set is never touched.
Embeddings are cached in results/clip_embeddings.npz.
    python3 src/03_clip.py
"""
import numpy as np
import open_clip
import torch
from PIL import Image
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

from common import RESULTS, ROOT, load_dataset, write_preds

MODEL, PRETRAINED = "ViT-B-32-quickgelu", "openai"  # OpenAI weights were trained with QuickGELU
CHUBBY = ["a photo of a chubby cat", "a photo of an overweight cat", "a photo of a round, heavyset cat"]
SKINNY = ["a photo of a skinny cat", "a photo of a thin cat", "a photo of a lean, slender cat"]
LEVELS = {1: "an emaciated cat with visible ribs and hip bones", 2: "a very thin, bony cat", 3: "a thin cat",
          4: "a lean cat", 5: "a cat at a healthy, ideal weight", 6: "a slightly overweight cat",
          7: "an overweight cat with a round belly", 8: "an obese cat", 9: "a severely obese cat"}
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
CACHE = RESULTS / "clip_embeddings.npz"


def clip_round(x):
    return int(min(9, max(1, round(float(x)))))


def quantile_map(train_scores, train_labels, scores):
    """Map continuous scores to BCS so their spread matches the training labels (monotone, fit on train only)."""
    levels = np.arange(train_labels.min(), train_labels.max() + 1)
    cum = np.cumsum([np.mean(train_labels == k) for k in levels])[:-1]
    cuts = np.quantile(train_scores, cum)
    return levels[np.searchsorted(cuts, scores, side="right")]


@torch.no_grad()
def main():
    rows = load_dataset()
    model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
    model = model.eval().to(DEVICE)
    tok = open_clip.get_tokenizer(MODEL)

    ids = [r["image_id"] for r in rows]
    if CACHE.exists() and list(np.load(CACHE)["ids"]) == ids:
        emb = np.load(CACHE)["emb"]
    else:
        feats = []
        for i in range(0, len(rows), 32):
            batch = torch.stack([preprocess(Image.open(ROOT / r["relpath"]).convert("RGB")) for r in rows[i:i + 32]])
            f = model.encode_image(batch.to(DEVICE)).float()
            feats.append((f / f.norm(dim=-1, keepdim=True)).cpu().numpy())
            print(f"\r  embedded {min(i + 32, len(rows))} / {len(rows)} photos", end="", flush=True)
        print()
        emb = np.concatenate(feats)
        RESULTS.mkdir(exist_ok=True)
        np.savez(CACHE, ids=np.array(ids), emb=emb)

    def text_emb(prompts):
        t = model.encode_text(tok(prompts).to(DEVICE)).float()
        return (t / t.norm(dim=-1, keepdim=True)).cpu().numpy()

    scale = float(model.logit_scale.exp())
    split = np.array([r["split"] for r in rows])
    y = np.array([r["bcs"] for r in rows])
    fit, te = np.isin(split, ["train", "val"]), split == "test"
    test_rows = [r for r in rows if r["split"] == "test"]

    # c1a: chubby vs skinny prompt groups (averaged text embeddings), chonk = P(chubby) x 100
    groups = np.stack([text_emb(CHUBBY).mean(0), text_emb(SKINNY).mean(0)])
    groups /= np.linalg.norm(groups, axis=1, keepdims=True)
    logits = scale * emb @ groups.T
    chonk = 100 * np.exp(logits[:, 0]) / np.exp(logits).sum(1)
    pred_1a = quantile_map(chonk[fit], y[fit], chonk[te])
    write_preds("c1a_clip_chubby_skinny", test_rows, pred_1a, chonk[te])

    # c1b: one prompt per BCS level, probability-weighted level
    lv = text_emb([f"a photo of {LEVELS[k]}" for k in range(1, 10)])
    p = np.exp(scale * emb @ lv.T)
    p /= p.sum(1, keepdims=True)
    ev = p @ np.arange(1, 10)
    write_preds("c1b_clip_bcs_levels", test_rows, [clip_round(v) for v in ev[te]], ev[te])

    # c2: ridge probe; alpha by 5-fold CV, then quantile mapping fit on out-of-fold predictions
    folds = KFold(5, shuffle=True, random_state=0)
    alpha = RidgeCV(alphas=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30], cv=folds).fit(emb[fit], y[fit]).alpha_
    oof = cross_val_predict(Ridge(alpha=alpha), emb[fit], y[fit], cv=folds)
    s = Ridge(alpha=alpha).fit(emb[fit], y[fit]).predict(emb[te])
    write_preds("c2_clip_probe", test_rows, quantile_map(oof, y[fit], s), s)
    print(f"Device {DEVICE}. Probe alpha {alpha}.")
    print("Wrote results/preds_c1a_clip_chubby_skinny.csv, preds_c1b_clip_bcs_levels.csv, preds_c2_clip_probe.csv")


if __name__ == "__main__":
    main()
