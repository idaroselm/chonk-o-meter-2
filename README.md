# Chonk-O-meter 2.0: Can a small vision-language model judge a cat's body condition from a phone photo?

Ida Metiam · DS 5690 Generative AI Models in Theory and Practice · Vanderbilt University · Fall 2026

**Video:** [VIDEO LINK] · **Demo:** [Hugging Face Space](https://huggingface.co/spaces/idaroselm/chonk-o-meter-2) (code in [`app/`](app/)) · **Plan and findings log:** [`results/FINDINGS.md`](results/FINDINGS.md)

**In short.** I scored 480 cat photos on the veterinary 9-point Body Condition Score (BCS) and compared four ways of
adapting two models to the task: CLIP and Qwen3-VL-4B, each used as-is and with training.

- Guessing each breed's average score is a strong floor (kappa 0.52). No condition clearly beats it on overall agreement.
- The untrained vision-language model collapses to "ideal" (5 for 96 of 98 test photos). LoRA fine-tuning on 198
  labeled photos fixes this (kappa +0.48) and gives the best "heavier than ideal" detection of any condition.
- Training barely changes CLIP; for the generative model it is the difference between unusable and the best scorer.
- Every model that learns from my labels also learns that long-haired cats get higher scores.
- My own blind re-label agreement (kappa 0.68) sets the ceiling; the best models reach about three-quarters of it.

![Results by condition](figures/fig1_conditions.png)

## 1. Purpose

A "how chonky is my cat?" tool is easy to build with a zero-shot image-text model, and it breaks on the photos people
actually take. A first version I sketched with CLIP, as an untrained side feature of my DS 5660 project (no code or data from it
are reused here), scored an indoor phone photo of a house cat as a "chubby dog, 96."
Zero-shot models match a photo to words like "chubby" with no notion of what a veterinarian looks for, so fur, pose
and camera angle can mislead them.

Body condition is a good test case for three reasons. It has a published scale: the 9-point BCS (1 emaciated, 5 ideal,
9 grossly obese) tracks body fat measured by DEXA (r = 0.87; Bjornvad et al., 2011), and the WSAVA chart describes each
score in words a model can be prompted with. It has a built-in hard case: the chart's visual cues (visible ribs, waist,
abdominal fat pad) are written for short-haired cats, and long fur hides them. And it needs both seeing and reasoning,
which is where generative vision-language models (VLMs) should have an edge over contrastive embeddings.

**Background.** CLIP learns a shared image-text embedding by contrastive training and classifies zero-shot by
comparing an image with text prompts (Radford et al., 2021). LLaVA-style VLMs project image features into a language
model and are instruction-tuned to answer about images (Liu et al., 2023); Qwen3-VL is a recent open family of such
models (Bai et al., 2025). LoRA adapts a large model by training small low-rank updates to its weight matrices (Hu et
al., 2021). Recent work keeps finding simple visual judgments that VLMs get wrong, such as reading analog clocks
(Saxena et al., 2025) or being steered by an unrelated symbol in the image (Tartaglini et al., 2026), which motivates
measuring this task rather than assuming a strong model can do it.

**Research question.** On photos of house cats, how much does each step (zero-shot embeddings, a trained probe, rubric
prompting, LoRA fine-tuning) improve agreement with human BCS labels, and does long fur fool the models?

## 2. Methods

**Data.** 480 cat photos from the Oxford-IIIT Pet dataset (40 from each of 12 breeds), which look like everyday phone
and web photos. I scored each on the 9-point BCS with a keyboard labeling tool (`label_tool/`) that hides the file
name, because the name contains the breed. 152 photos were unscorable (face close-ups, hidden bodies), leaving 328.
Scores run 3-8 and cluster at 4-6 (3: 11, 4: 51, 5: 155, 6: 91, 7: 19, 8: 1). I also recorded the view (front, side,
lying, top-down) and coat (long, short, hairless). Split, stratified by coat and score band with a fixed seed:
198 train, 32 validation, 98 test.

**Conditions.** A 2x2 of model type (contrastive vs. generative) by adaptation (as-is vs. trained), plus two floors.

| # | Condition | Model | What is trained | Course connection |
| --- | --- | --- | --- | --- |
| Floor | Always 5; breed average from training labels | none | nothing | Baselines |
| 1 | Zero-shot CLIP: (a) "chubby" vs. "skinny" prompts, (b) one prompt per score | CLIP ViT-B/32 | nothing | Contrastive models, zero-shot transfer |
| 2 | Linear probe on CLIP image features | CLIP ViT-B/32 | a ridge regression head | Transfer learning (frozen body, new head) |
| 3 | Zero-shot VLM with the BCS rubric in the prompt: score first or reason first | Qwen3-VL-4B-Instruct | nothing | Multimodal models, prompting, prefill |
| 4 | LoRA fine-tune on the 198 training photos, 3 seeds | Qwen3-VL-4B-Instruct | LoRA adapters (r = 16) | PEFT / SFT |

**How each condition produces a score.**

- *1a.* With image embedding $f(x)$, averaged prompt embeddings $t_{chubby}$ and $t_{skinny}$ and CLIP's temperature
  $\tau$, the chonk score is $s = \mathrm{softmax}_{chubby}(\tau \cos(f(x), t_g))$. It has no BCS units, so it is mapped
  to 1-9 by matching the label distribution (quantile mapping, fit on training and validation labels only).
- *1b.* Nine prompts, one per score; the prediction is $\sum_k k \cdot \mathrm{softmax}_k(\tau \cos(f(x), t_k))$, with no fitting.
- *2.* Ridge regression $\hat y = w^\top f(x) + b$, regularization chosen by 5-fold cross-validation, mapped to 1-9 with
  the same quantile mapping fit on out-of-fold predictions (plain rounding put almost every cat at 5).
- *3 and 4.* The answer is **prefilled** with `{"bcs": ` so the model's next token is the score digit. The prediction is
  the most likely digit, and the continuous score is $\sum_{k=1}^{9} k \cdot p(k \mid x, \text{prompt})$, so no output
  can fail to parse. The reason-first variant prefills `{"reason": "` instead, and the score is read at the digit
  after `"bcs":`.
- *4.* LoRA replaces each attention projection $W$ (q, k, v, o in the language model; the vision encoder is frozen)
  with $W + \frac{\alpha}{r} BA$, $r = 16$, $\alpha = 32$. The loss is cross-entropy on the score token only, the
  assistant-only masking idea from SFT reduced to one token, weighted by $1/\sqrt{\text{class count}}$ so the model
  cannot win by always answering 5. Five epochs, learning rate 1e-4, effective batch 8, about 1.1 minutes per epoch on
  an NVIDIA L4. Each seed's epoch is chosen on validation kappa.

## 3. Evaluation

All conditions are scored once on the same 98 held-out test photos, with 95% bootstrap intervals (1,000 resamples).
Choices (prompt variants, regularization, epochs) were made on training or validation data only, and every test run
is reported.

| Metric | Why |
| --- | --- |
| Quadratic weighted kappa (headline) | Agreement beyond chance, penalizing big misses more. Within-1 accuracy is not used: always guessing 5 is within one point 94% of the time. |
| Over-ideal F1 (BCS 6 or higher) | The practical "chonk call": does the model catch the heavier cats? |
| Within-breed ranking | Spearman correlation after removing each breed's average from both the label and the score. Breed alone predicts much of the score, so this asks whether a model reads body shape rather than breed. |
| MAE, exact accuracy | Size of the miss, read against the floors. |

**Floors.** Always predicting 5 (kappa 0) and predicting the training average for the photo's breed (kappa 0.52).
The breed floor is the one that matters: a model that only recognizes the breed already reaches it.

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

**Paired comparisons (bootstrap, same test photos).**
- LoRA (seed 0) vs. the same model untrained, same prompt: kappa **+0.48** (+0.32 to +0.62).
- LoRA vs. the breed floor, kappa: +0.04, -0.01, +0.01 across seeds (intervals span roughly -0.15 to +0.15): a tie.
- LoRA vs. the breed floor, over-ideal F1: +0.11 (+0.01 to +0.21), +0.08 (-0.02 to +0.20), +0.09 (+0.01 to +0.19).
- CLIP 1a and the probe vs. the breed floor, kappa: -0.03 and +0.01: ties.

**Ceiling: my own consistency.** I re-scored 50 random photos blind, 11 days after the first pass. I gave the same
score 58% of the time and was within one point 92% of the time (kappa 0.68, 95% CI 0.49 to 0.81; MAE 0.50; no
drift, +0.04 on average; 2 photos I now called unscorable). No model can agree with my labels better than that. LoRA
(0.53) and the breed floor (0.52) each reach about three-quarters of it, and LoRA's average miss (MAE 0.48-0.54) is
about the size of my own re-label miss, measured on a different random sample
([`results/relabel_agreement.csv`](results/relabel_agreement.csv)).

**Training.** Validation kappa climbs within two epochs for all three seeds; the chosen epochs were 4, 5 and 4.
Across seeds, test kappa is 0.53 ± 0.02 and over-ideal F1 0.72 ± 0.01 (mean ± SD).

![LoRA validation curves](figures/fig3_lora_curves.png)

**Coat.** My labels average 5.73 for long-haired and 5.05 for short-haired cats in training and validation, and 5.57
vs. 5.10 on test. Models that learn from the labels overshoot the long-haired test cats.

![Bias by coat](figures/fig2_coat_bias.png)

![Example test photos](figures/fig4_examples.png)

## 5. Discussion

**The untrained VLM defaults to "ideal."** With the score-first prompt, Qwen3-VL-4B answered 5 for 96 of 98 test photos
and its reasons repeated the rubric's wording for a 5. Asked to describe the cat first, it spread its answers, but on
test it found no signal (kappa -0.03), and many reasons copied the rubric line for a 4 ("clear waist visible behind
the ribs, a slight tuck") even on face-on and lying photos where no waist is visible. The rubric gave the model
vocabulary, not the ability to map what it sees onto that vocabulary. A 20-photo validation pilot of this prompt had
looked promising (kappa 0.44); the held-out test set is what caught that it was noise.

**The fur instruction backfired.** The prompt told the model to judge body shape, not fur volume. It overcorrected:
it scored 17 of 28 long-haired test cats a 4, though I scored every one of them 5 or 6, and its reasons explicitly
discount the fur ("the long fur may make it appear larger, but the underlying body shape...").

**Training fixes the collapse, and mostly teaches breed.** LoRA on 198 photos moved kappa from 0.07 to 0.53 with the
same prompt and code, consistent across three seeds. It reaches the breed floor but does not clearly pass it, and its
predictions match the breed-average prediction on 70% of test photos. The CLIP probe tells the same story more starkly:
CLIP features encode breed well, so a head trained on them lands exactly on the floor (+0.01) with weak within-breed
ranking (0.18).

**But not only breed.** LoRA's within-breed ranking (0.29 on average) matches the best CLIP variant (0.31) and is
above the probe, and its over-ideal F1 beats the breed floor by about 0.09, with the interval excluding zero for two of
three seeds. It flags heavier cats somewhat better than breed alone. CLIP 1b shows a related pattern from the other
side: it ranks cats within a breed best of the CLIP variants but predicts almost every cat thin, so it has some sense
of body condition in the wrong units.

**Models trained on my labels inherit the coat pattern in them.** In training, I scored long-haired cats 0.7 points
higher than short-haired ones (5.73 vs. 5.05). Every condition that learns from the labels (breed floor, probe, LoRA)
then scores the long-haired test cats 0.3-0.5 points higher than I did. Because the labels come from the same photos,
this project can't separate whether the long-haired breeds here really are heavier or whether fur sways a human rater
too.

**What the results establish.** On this task and data, zero-shot use of either model is not enough; for the generative
model, a few hundred labeled examples with LoRA are the difference between unusable and the best scorer; and breed is
a strong shortcut that any evaluation of this task needs as a baseline.

**What they don't establish.** That any model reads body condition better than breed alone on overall agreement: with
98 test photos, kappa differences under about 0.13 cannot be told apart. Or that the scores match true body fat: the
labels are one person's visual estimates.

## 6. Limitations, next steps and connections to the course

**Limitations.**
- **One labeler, photo only.** Veterinarians score BCS partly by touch; these labels are visual estimates by one person.
  My blind re-label of 50 photos agreed at kappa 0.68 (58% exact, 92% within one point), which caps what any model
  can show. My view tags agreed only 58% of the time, so the by-view splits in `results/` are not reliable.
- **Narrow label range.** Scores cluster at 4-6 with almost no very thin or obese cats, which caps what any metric can show.
- **Breed and coat are confounded with the label**, and the dataset over-represents show-quality breeds rather than
  typical household cats.
- **Small test set** (98 photos): differences under about 0.13 kappa are not resolvable.
- **One prompt family and one LoRA configuration** were tried; other prompts, ranks or a larger model could change the picture.

**Where it is appropriate.** A Chonk-O-meter like this is a fun visual estimate, useful for curiosity or as a prompt to
check with a vet. It is not a health assessment and should not be used to make decisions about a cat's diet or care.

**Next steps.** More labels at the extremes of the scale; a second labeler to measure agreement; photos of mixed-breed
household cats to remove the breed shortcut; distillation from a larger VLM's labels as a cheaper source of training
data; and testing whether removing the fur instruction changes the zero-shot result.

**Connections to the course.** Contrastive vs. generative multimodal models (CLIP vs. a LLaVA-style VLM); transfer
learning with a frozen body and a new head (the probe); prefill and response formatting (score-first vs. reason-first);
SFT with assistant-only loss and PEFT with LoRA; and the course's recurring question of what the evidence does and does
not show.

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

Labeling keys: `S` side, `T` top-down, `L` lying/curled, `F` front; `H` cycles coat; `1`-`9` score; `U` unscorable;
`B` back. Re-label check: `python label_tool/label_app.py --relabel 50`.

## Repository layout

```
label_tool/   prepare_photos.py (download + sample), label_app.py (browser labeling tool)
data/         manifest.csv, labels.csv (my BCS labels), splits.csv  (photos are downloaded, not committed)
src/          01-10: splits, floors, CLIP, zero-shot VLM, Colab bundle, evaluation, figures; common.py (metrics)
notebooks/    c4_lora_colab.ipynb (condition 4)
results/      preds_<condition>.csv, test_metrics*.csv, c4_history.csv, c4_run.json, reasons, FINDINGS.md
figures/      fig1-fig4
app/          Gradio demo, self-contained (includes the condition 4 LoRA adapter); deployed as a Hugging Face Space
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

Solo project by Ida Metiam: research question and design, all 480 labels, experiments, analysis, write-up and video.
Code and drafting were assisted by Claude (Anthropic); I reviewed every design decision and result.
