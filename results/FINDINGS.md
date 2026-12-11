# Running findings log (raw material for the write-up)

## Nov 29: labels
- 480 Oxford-IIIT Pet cat photos labeled (40 per breed), 328 scorable (152 face close-ups / hidden bodies).
- Scores cluster at 4-6 (3: 11, 4: 51, 5: 155, 6: 91, 7: 19, 8: 1). Always-5 is within 1 point 94% of the time,
  so kappa and over-ideal F1 (BCS >= 6) are the headline metrics, not within-1 accuracy.
- My labels: long-haired mean 5.7 vs short-haired 5.1. Breed mean alone reaches kappa 0.52 on test.
- Split (seed 2026, stratified coat x band): 198 train / 32 val / 98 test.

## Nov 29: conditions 1-2 (CLIP ViT-B/32)
- 1a chubby vs skinny prompts: kappa 0.49, tied with the breed floor (diff -0.03, CI -0.18 to +0.12). Within-breed rho 0.21.
- 1b one prompt per BCS level: kappa 0.19; predicts almost every cat thin (mostly 1-4) but ranks them (rho 0.50).
  Best within-breed signal of CLIP (0.31): some sense of body condition, wrong units.
- 2 ridge probe on CLIP embeddings: kappa 0.52, tied with the breed floor (+0.01); within-breed 0.18 (CI touches 0).
  Likely learned breed, which CLIP features encode well.

## Nov 29: condition 3 (Qwen3-VL-4B-Instruct, zero-shot, rubric prompt)
- score_first prompt (prefill '{"bcs": '), 20-photo val pilot: collapse. 4B said 5 for 20/20 (score range 4.95-5.01);
  2B said 6 for 17/20. Reasons quoted the rubric line for BCS 5. Committing before describing -> "ideal" default.
- reason_first prompt (prefill '{"reason": "'), val pilot looked promising (20 photos: kappa 0.44, preds 3-7)...
- ...but on the 98 test photos: kappa -0.03, within-breed rho -0.17, MAE 1.03. No signal. Lesson: a 20-photo
  pilot is too small to judge; the held-out test set caught it.
- Fur instruction overcorrected: long-haired cats predicted 4 in 17/28 (I labeled all of them 5-6; bias -0.82).
  Reasons explicitly discount fur ("long fur may make it appear larger, but the underlying shape...").
- Reasons are template-like: many repeat the rubric's BCS-4 line ("clear waist visible behind the ribs, a slight
  tuck, and minimal belly fat"), even on front-on and lying photos where no waist is visible.
- Test set used once for condition 3 (reason_first only). Any further prompt variant must be chosen on the full
  32-photo validation set, and every test run reported.

## Nov 30: condition 3 score_first on test (from the Colab notebook, untrained model, same code path as LoRA)
- Collapse confirmed on test: predicted 5 for 96/98 photos. Kappa 0.07, over-ideal F1 0.11, within-breed 0.09.

## Nov 30: condition 4 (LoRA on Qwen3-VL-4B, score_first prompt, 3 seeds, NVIDIA L4)
- Setup: r=16, alpha=32, dropout 0.05, q/k/v/o of the language model only; 5 epochs, lr 1e-4, effective batch 8;
  loss = class-weighted CE on the score digit after the '{"bcs": ' prefill. Best epoch on validation: 4, 5, 4.
  About 1.1 min per epoch on the L4.
- Test (98 photos): kappa 0.552 / 0.505 / 0.522 (mean 0.527, sd 0.024); over-ideal F1 0.732 / 0.704 / 0.716
  (mean 0.718); MAE 0.50 / 0.54 / 0.48; within-breed rho 0.31 / 0.23 / 0.33 (mean 0.29).
- Training effect, same prompt and code: kappa +0.48 over zero-shot (95% CI +0.32 to +0.62). LoRA fixes the collapse.
- Vs the breed floor: kappa tied (+0.04, -0.01, +0.01; CIs about +/-0.13). Over-ideal F1 higher by +0.11, +0.08,
  +0.09 (CIs +0.01 to +0.21, -0.02 to +0.20, +0.01 to +0.19): modest evidence it makes the "heavier than ideal"
  call better than breed alone. Seed 0 agrees with the breed-mean prediction on 70% of test photos.
- Within-breed ranking 0.29 on average: about CLIP's best (1b, 0.31) and above the CLIP probe (0.18). So LoRA
  learned breed plus a modest amount of body-shape signal.
- Coat: long-haired bias +0.3 to +0.5 (breed floor +0.43): it learned my higher scores for long-haired breeds.
- Power: with 98 test photos, kappa differences under about 0.13 can't be told apart. That is a limitation to state.

## Dec 10: re-label check (my own consistency, the ceiling)
- Blind re-score of 50 random scorable photos, 11 days after the first pass (median 10 s per photo, none rushed).
- 48 scored both times (2 now unscorable). Exact 58%, within one point 92%, MAE 0.50, kappa 0.68 (95% CI 0.49 to
  0.81). Second minus first: -2: 3, -1: 5, 0: 28, +1: 11, +2: 1 (mean +0.04, no drift).
- LoRA (0.53) and the breed floor (0.52) reach about three-quarters of my self-agreement. LoRA's test MAE (0.48-0.54)
  is about my own re-label MAE (different photo sample, so a rough comparison).
- View tags agreed only 58%: the by-view splits are unreliable. Coat tags agreed 96%.
