# Chonk-O-meter 2.0: Can a small vision-language model judge a cat's body condition from a phone photo?

Ida Metiam · DS 5690 Generative AI Models in Theory and Practice · Vanderbilt University · Fall 2026

**Video:** [recorded presentation, 12:49](video/Metiamil_DS5690_Final_Project.mp4) ([slides](video/Chonk-O-meter%202.0%20Video%20Slides.pptx)) · **Demo:** [Hugging Face Space](https://huggingface.co/spaces/idaroselm/chonk-o-meter-2) (code in [`app/`](app/)) · **Plan and findings log:** [`results/FINDINGS.md`](results/FINDINGS.md)

**In short.** I scored 480 cat photos on the veterinary 9-point Body Condition Score (BCS) and compared four ways of
adapting two models, CLIP and Qwen3-VL-4B, each used as-is and with training.

- **Breed is a strong shortcut.** Guessing each breed's average score reaches kappa 0.52, and no condition clearly
  beats it on overall agreement.
- **Training rescues the generative model.** Untrained, Qwen3-VL-4B answers "ideal" (5) for 96 of 98 test photos;
  LoRA on 198 labeled photos raises kappa by 0.48 and gives the best detection of heavier-than-ideal cats. Training
  barely changes CLIP.
- **Models inherit the labels' patterns.** Every model trained on my labels scores long-haired cats higher.
- **The ceiling is 0.68.** My own blind re-label agreement caps what any model can show; the best models reach about
  three-quarters of it.

![Results by condition](figures/fig1_conditions.png)

## 1. Purpose

A zero-shot "how chonky is my cat?" tool is easy to build and tends to break on real phone photos: an early CLIP
version, an untrained side feature of my DS 5660 project (no code or data reused here), scored a house cat as a
"chubby dog, 96." This project asks a broader question on a small scale: when a model judges an image, is it reading
what is actually in the picture?

Body condition is a good test case. The 9-point BCS (1 emaciated, 5 ideal, 9 obese) tracks DEXA body fat (r = 0.87;
Bjornvad et al., 2011), the WSAVA chart describes each score in words a model can be prompted with, and long fur hides
the chart's cues (ribs, waist, belly fat).

**Background.** CLIP scores an image against text prompts (Radford et al., 2021); LLaVA-style VLMs such as Qwen3-VL
feed image features to an instruction-tuned language model (Liu et al., 2023; Bai et al., 2025); LoRA fine-tunes with
low-rank weight updates (Hu et al., 2021). VLMs still miss simple visual judgments (Saxena et al., 2025; Tartaglini et
al., 2026).

**Research question.** How much does each step (zero-shot embeddings, a trained probe, rubric prompting, LoRA) improve
agreement with human BCS labels, and does a model judge body shape rather than shortcuts like breed or long fur?

## 2. Methods

**Data.** I scored 480 Oxford-IIIT Pet photos (40 per breed, 12 breeds) with a labeling tool (`label_tool/`) that
hides the breed. 328 were scorable, with scores from 3 to 8 clustered at 4-6. Split by fixed seed, stratified by coat
and score band: 198 train, 32 validation, 98 test.

**Conditions.** A 2x2 of model type (contrastive vs. generative) by adaptation (as-is vs. trained), against two floors.

| # | Condition | Model | What is trained | Course connection |
| --- | --- | --- | --- | --- |
| Floor | Always 5; breed average from training labels | none | nothing | Baselines |
| 1 | Zero-shot CLIP: (a) "chubby" vs. "skinny" prompts, (b) one prompt per score | CLIP ViT-B/32 | nothing | Contrastive models, zero-shot transfer |
| 2 | Linear probe on CLIP image features | CLIP ViT-B/32 | a ridge regression head | Transfer learning (frozen body, new head) |
| 3 | Zero-shot VLM with the BCS rubric in the prompt: score first or reason first | Qwen3-VL-4B-Instruct | nothing | Multimodal models, prompting, prefill |
| 4 | LoRA fine-tune on the 198 training photos, 3 seeds | Qwen3-VL-4B-Instruct | LoRA adapters (r = 16) | PEFT / SFT |

**How each condition produces a score.**

- *1a.* $s = \mathrm{softmax}_{chubby}(\tau \cos(f(x), t_g))$ over "chubby" and "skinny" prompt embeddings $t_g$,
  quantile-mapped to 1-9 on training and validation labels.
- *1b.* One prompt per score: $\sum_k k \cdot \mathrm{softmax}_k(\tau \cos(f(x), t_k))$, no fitting.
- *2.* Ridge regression $\hat y = w^\top f(x) + b$ (5-fold CV), quantile-mapped on out-of-fold predictions.
- *3 and 4.* The answer is prefilled with `{"bcs": ` so the next token is the score; the score is
  $\sum_{k=1}^{9} k \cdot p(k \mid x, \text{prompt})$. Reason-first prefills `{"reason": "` instead.
- *4.* LoRA adds $\frac{\alpha}{r} BA$ to the language model's q, k, v, o projections ($r = 16$, $\alpha = 32$, vision
  frozen); cross-entropy on the score token only, weighted by $1/\sqrt{\text{class count}}$ so that always answering
  5 doesn't pay; 5 epochs on an NVIDIA L4, epoch chosen on validation kappa.

## 3. Evaluation

Every condition is scored once on the same 98 test photos with 95% bootstrap intervals; all choices were made on
training or validation data.

| Metric | Why |
| --- | --- |
| Quadratic weighted kappa (headline) | Agreement beyond chance, penalizing big misses more. Within-1 accuracy is not used: always guessing 5 is within one point 94% of the time. |
| Over-ideal F1 (BCS 6 or higher) | The practical "chonk call": does the model catch the heavier cats? |
| Within-breed ranking | Spearman correlation after removing each breed's average from both the label and the score. Breed alone predicts much of the score, so this asks whether a model reads body shape rather than breed. |
| MAE, exact accuracy | Size of the miss, read against the floors. |

**Floors.** Always 5 (kappa 0), and each breed's training average (kappa 0.52), which a model that only recognizes
breed already reaches.

## 4. Results

| Condition | Kappa (95% CI) | Over-ideal F1 (95% CI) | MAE | Exact | Within-breed |
| --- | --- | --- | --- | --- | --- |
| Always 5 | 0.00 | 0.00 | 0.56 | 0.50 | 0.00 |
| Breed average | 0.52 (0.37 to 0.65) | 0.63 (0.48 to 0.76) | 0.48 | 0.56 | 0.00 |
| 1a CLIP: chubby vs. skinny | 0.49 (0.32 to 0.63) | 0.53 (0.37 to 0.67) | 0.61 | 0.46 | 0.21 |
| 1b CLIP: one prompt per score | 0.19 (0.12 to 0.27) | 0.30 (0.10 to 0.47) | 1.88 | 0.11 | 0.31 |
| 2 CLIP + linear probe | 0.52 (0.37 to 0.64) | 0.65 (0.50 to 0.77) | 0.59 | 0.48 | 0.18 |
| 3 VLM zero-shot, score first | 0.07 (0.00 to 0.18) | 0.11 (0.00 to 0.29) | 0.55 | 0.51 | 0.09 |
| 3 VLM zero-shot, reason first | -0.03 (-0.20 to 0.18) | 0.15 (0.00 to 0.31) | 1.03 | 0.29 | -0.17 |
| 4 VLM + LoRA, seed 0 | 0.55 (0.42 to 0.66) | 0.73 (0.62 to 0.84) | 0.50 | 0.54 | 0.31 |
| 4 VLM + LoRA, seed 1 | 0.51 (0.36 to 0.63) | 0.70 (0.58 to 0.82) | 0.54 | 0.52 | 0.23 |
| 4 VLM + LoRA, seed 2 | 0.52 (0.38 to 0.65) | 0.72 (0.58 to 0.83) | 0.48 | 0.57 | 0.33 |

Full outputs, including by-coat and by-view splits: [`results/test_metrics.csv`](results/test_metrics.csv),
[`results/test_metrics_by_coat.csv`](results/test_metrics_by_coat.csv), [`results/test_metrics_by_view.csv`](results/test_metrics_by_view.csv).

**Paired comparisons (bootstrap, same photos).** LoRA vs. the same model untrained: kappa **+0.48** (+0.32 to +0.62).
LoRA vs. the breed floor: kappa +0.04, -0.01, +0.01 by seed (a tie); over-ideal F1 +0.11, +0.08, +0.09 (interval
excludes zero for seeds 0 and 2). CLIP 1a and the probe vs. the floor: ties.

**Ceiling.** Re-scoring 50 photos blind, I matched myself 58% of the time and was within one point 92% (kappa 0.68,
0.49 to 0.81; [`results/relabel_agreement.csv`](results/relabel_agreement.csv)). The best models reach about
three-quarters of this ceiling.

**Training and coat.** LoRA converges within two epochs (test kappa 0.53 ± 0.02 across seeds). My labels average
5.73 for long-haired vs. 5.05 for short-haired cats, and models trained on them overshoot long-haired test cats.

![LoRA validation curves](figures/fig3_lora_curves.png)

![Bias by coat](figures/fig2_coat_bias.png)

![Example test photos](figures/fig4_examples.png)

## 5. Discussion

**The untrained VLM defaults to "ideal."** Score-first, it answered 5 for 96 of 98 photos. My hypothesis, not tested
here, is that instruction tuning favors the safe, plausible answer, and 5 is the safest score. Reason-first, it spread
its answers but found no signal (kappa -0.03), often copying the rubric's wording for a 4 even when no waist was
visible. The rubric gave it vocabulary, not the ability to map what it sees onto it; a promising 20-photo pilot (0.44)
turned out to be noise. Told to ignore fur, it scored 17 of 28 long-haired cats a 4; I scored all of them 5 or 6.

**Training fixes the collapse, mostly by teaching breed.** LoRA ties the breed floor and matches its prediction on
70% of photos; the CLIP probe lands on the floor too, since CLIP features encode breed. But LoRA also ranks cats
within a breed (0.29, like the best CLIP variant) and catches heavier cats better than the floor.

**Models inherit the coat pattern in the labels.** Every trained condition scores long-haired cats 0.3-0.5 points
higher than I did; these labels can't tell whether those breeds are heavier or fur sways the rater too.

**What this shows, and doesn't.** Zero-shot use isn't enough here; a few hundred labels with LoRA turn the
generative model from unusable into the best scorer; and breed is a baseline this task needs. It does not show that
any model beats breed on overall agreement (98 photos can't separate kappa differences under about 0.13), or that the
scores match true body fat.

## 6. Limitations and next steps

**Limitations.** One person's visual labels (vets also score by touch), capped by my 0.68 self-agreement; view tags
agreed only 58%, so by-view splits are unreliable. Scores cluster at 4-6, breed and coat are confounded with the
label, photos lean toward show breeds, the test set is small, and I tried one prompt family and one LoRA setup.

**Where it is appropriate.** Today this is a visual estimate for curiosity, not a health assessment or a basis for
diet or care decisions. A natural future use is veterinary telemedicine: helping a vet screen or track a cat's body
condition from owner-submitted photos between visits. That would need veterinarian labels, validation against hands-on
scoring and everyday household cats, and it would support a vet's judgment, not replace it.

**Next steps.** More labels at the extremes, a second labeler, mixed-breed household cats, a zero-shot run without
the fur instruction, and validation against veterinarian-scored BCS.

**Connections to the course.** Contrastive vs. generative multimodal models, transfer learning, prefill, SFT with
assistant-only loss and LoRA; and checking what the evidence shows with a shortcut floor, a label ceiling and a
held-out test set.

## Reproduce

Tested with Python 3.13 on an Apple M4 Mac (conditions 1-3) and a Colab L4 GPU (condition 4). From this folder:

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

python label_tool/prepare_photos.py      # download Oxford-IIIT Pet (~790 MB), sample 40 cats per breed
python label_tool/label_app.py           # optional: label in the browser (my labels are in data/labels.csv)
python src/01_build_splits.py            # train / val / test split
python src/02_trivial_baselines.py       # floors
python src/03_clip.py                    # conditions 1a, 1b, 2 (Mac MPS, CUDA or CPU)
python src/04_vlm_zeroshot.py --model 4b --prompt reason_first   # condition 3 (about 12 min on an M4 Mac)
python src/05_make_colab_bundle.py       # data bundle for condition 4
# condition 4: run notebooks/c4_lora_colab.ipynb on a Colab L4 GPU, unzip c4_results.zip here
python src/09_evaluate.py                # all metrics, CIs, splits -> results/
python src/10_figures.py                 # figures -> figures/
python src/12_relabel_agreement.py       # my own consistency (after label_app.py --relabel 50)
python src/11_build_demo_assets.py       # copy prompt, CLIP mapping, adapter and examples into app/
python app/app.py                        # demo at http://127.0.0.1:7860
```


## Repository layout

```
label_tool/   prepare_photos.py (download + sample), label_app.py (browser labeling tool)
data/         manifest.csv, labels.csv (my BCS labels), labels_relabel.csv (blind re-label), splits.csv
              (photos are downloaded by the scripts, not committed)
src/          01-12: splits, floors, CLIP, zero-shot VLM, Colab bundle, evaluation, figures, demo assets, re-label check;
              common.py (shared metrics)
notebooks/    c4_lora_colab.ipynb (condition 4)
results/      preds_<condition>.csv, test_metrics*.csv, c4_history.csv, c4_run.json, reasons, FINDINGS.md
figures/      fig1-fig4
app/          Gradio demo, self-contained (includes the condition 4 LoRA adapter); deployed as a Hugging Face Space
video/        the recorded presentation (Metiamil_DS5690_Final_Project.mp4) and its slides (.pptx)
LICENSE       MIT (code)
```

## Data, models and licenses

- **Photos:** [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) (Parkhi et al., 2012), CC BY-SA 4.0;
  copyright stays with the photographers. Photos are downloaded by the scripts, not redistributed;
  `figures/fig4_examples.png` contains six of them and is shared under CC BY-SA 4.0.
- **Labels:** my own BCS scores (`data/labels.csv`). The labeling tool's score cues are my paraphrase of the
  [WSAVA feline BCS chart](https://vmc.usask.ca/documents/body-condition-score-chart-cats.pdf).
- **Models:** CLIP ViT-B/32, OpenAI weights via [open_clip](https://github.com/mlfoundations/open_clip);
  [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and Qwen3-VL-2B-Instruct (pilot only).
  Check each model card for its license.
- **Code:** MIT ([`LICENSE`](LICENSE)). The photos, figure 4 and the demo's example images keep their own licenses above.

## References

- Bai, S., et al. (2025). Qwen3-VL Technical Report. arXiv:2511.21631.
- Bjornvad, C. R., et al. (2011). Evaluation of a nine-point body condition scoring system in physically inactive pet cats. *American Journal of Veterinary Research*, 72, 433-437.
- Hu, E. J., et al. (2021). LoRA: Low-Rank Adaptation of Large Language Models. arXiv:2106.09685.
- Liu, H., et al. (2023). Visual Instruction Tuning (LLaVA). arXiv:2304.08485.
- Parkhi, O. M., Vedaldi, A., Zisserman, A., & Jawahar, C. V. (2012). Cats and Dogs. *CVPR*.
- Radford, A., et al. (2021). Learning Transferable Visual Models From Natural Language Supervision (CLIP). arXiv:2103.00020.
- Saxena, R., Gema, A. P., & Minervini, P. (2025). Lost in Time: Clock and Calendar Understanding Challenges in Multimodal LLMs. arXiv:2502.05092.
- Tartaglini, A. R., et al. (2026). A Heart Means Recursion: Exploring Visual Meaning and Communication in VLMs. arXiv:2610.36449.
- WSAVA Global Nutrition Committee. Body Condition Score chart, cats.

## Contributions

This is a solo project. I framed the research question and the design, labeled all 480 photos, ran the experiments and
the analysis, and wrote this README and the video. Claude (Anthropic) assisted with code and drafting; I reviewed every
design decision and result.
