"""Condition 3: a small open VLM (Qwen3-VL Instruct), zero-shot, prompted with the 9-point BCS rubric.

Two prompt designs, same rubric:
  score_first   answer prefilled with '{"bcs": ', so the next token is the score digit. In the Nov 29 pilot both
                models collapsed to one answer (4B: 5 for 20/20 photos), committing before describing anything.
  reason_first  answer prefilled with '{"reason": "': the model describes waist, belly and outline first, then
                writes "bcs". The score is read from the logits at the digit right after '"bcs":'.
Either way:  pred = most likely digit;  score = probability-weighted digit (continuous, for ranking metrics).

    python src/04_vlm_zeroshot.py --pilot --models 2b 4b --prompt score_first   # model check, 20 val photos
    python src/04_vlm_zeroshot.py --pilot --models 4b --prompt reason_first     # prompt check, 20 val photos
    python src/04_vlm_zeroshot.py --model 4b --prompt reason_first              # full run, 98 test photos
Outputs: results/pilot_c3_<model>_<prompt>.csv (pilot); results/preds_c3_<prompt>.csv,
results/reasons_c3_<prompt>.csv and results/c3_<prompt>_run.json (full run).
"""
import argparse
import json
import re
import time

import torch
from PIL import Image

from common import RESULTS, ROOT, load_dataset, metrics, spearman, write_csv, write_preds

MODELS = {"2b": "Qwen/Qwen3-VL-2B-Instruct", "4b": "Qwen/Qwen3-VL-4B-Instruct"}
RUBRIC = """Estimate this house cat's Body Condition Score (BCS) from the photo, on the 9-point veterinary scale:
1 Emaciated: ribs, spine and hip bones visible from a distance; severe abdominal tuck; no fat.
2 Very thin: ribs easily visible on short-haired cats; spine obvious; pronounced tuck.
3 Thin: bony outline clear; obvious waist; almost no belly fat.
4 Lean: clear waist behind the ribs; slight tuck; little belly fat.
5 Ideal: well proportioned; waist visible but not pronounced; small belly fat pad.
6 Slightly overweight: waist and belly pad noticeable; no tuck.
7 Overweight: waist hard to see; rounded belly; moderate belly fat pad.
8 Obese: no waist; obviously round belly; fat over the lower back.
9 Severely obese: heavy fat on back, face and legs; distended belly.
Judge body shape (waist, belly, overall outline), not fur volume: long fur can make a cat look bigger than it is."""
PROMPTS = {
    "score_first": (RUBRIC + '\nAnswer with JSON only: {"bcs": <integer 1-9>, "reason": "<one short sentence naming '
                    'the visual cues you used>"}', '{"bcs": '),
    "reason_first": (RUBRIC + "\nFirst describe what you can see of the waist, belly and overall outline, then give "
                     'the score that matches.\nAnswer with JSON only: {"reason": "<one or two sentences>", '
                     '"bcs": <integer 1-9>}', '{"reason": "'),
}
DEVICE = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16 if DEVICE in ("mps", "cuda") else torch.float32
MAX_SIDE = 768  # Oxford photos are ~500 px; this caps phone photos so inference stays fast


def load(model_key):
    try:
        from transformers import AutoModelForImageTextToText, AutoProcessor
    except ImportError as e:
        raise SystemExit(f"{e}\nUpgrade transformers: pip install -U 'transformers>=4.57' accelerate")
    mid = MODELS[model_key]
    print(f"Loading {mid} on {DEVICE} ({DTYPE}); the first time downloads the weights ...", flush=True)
    processor = AutoProcessor.from_pretrained(mid)
    model = AutoModelForImageTextToText.from_pretrained(mid, dtype=DTYPE).to(DEVICE).eval()
    digit_ids = []
    for d in "123456789":
        ids = processor.tokenizer.encode(d, add_special_tokens=False)
        assert len(ids) == 1, f"digit {d} is not a single token"
        digit_ids.append(ids[0])
    return processor, model, digit_ids


def open_image(relpath):
    im = Image.open(ROOT / relpath).convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im


@torch.no_grad()
def score_photo(processor, model, digit_ids, image, prompt_key):
    prompt, prefill = PROMPTS[prompt_key]
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + prefill
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(DEVICE)
    out = model.generate(**inputs, max_new_tokens=60 if prompt_key == "score_first" else 140, do_sample=False,
                         output_logits=True, return_dict_in_generate=True)
    seq = out.sequences[0, inputs["input_ids"].shape[1]:].tolist()
    reply = prefill + processor.tokenizer.decode(seq, skip_special_tokens=True)
    # find the generation step that wrote the score digit
    step = 0 if prompt_key == "score_first" else None
    if step is None:
        for t, tok in enumerate(seq):
            if tok in digit_ids and re.search(r'"bcs"\s*:\s*$', prefill + processor.tokenizer.decode(seq[:t])):
                step = t
                break
    m = re.search(r'"reason"\s*:\s*"([^"]*)', reply)
    reason = m.group(1).strip() if m else ""
    if step is None:  # no score written (e.g. ran out of tokens): count as a failure, fall back to 5
        return {"pred": 5, "score": 5.0, "digit_mass": 0.0, "failed": 1, "reason": reason, "raw": reply.strip()}
    logits = out.logits[step][0].float()
    probs = torch.softmax(logits[digit_ids], dim=-1).cpu().tolist()
    pred = 1 + max(range(9), key=lambda k: probs[k])
    ev = sum((k + 1) * p for k, p in enumerate(probs))
    digit_mass = float(torch.softmax(logits, dim=-1)[digit_ids].sum())  # how sure it was that a digit comes next
    return {"pred": pred, "score": ev, "digit_mass": digit_mass, "failed": 0, "reason": reason, "raw": reply.strip()}


def run(model_key, photos, label, prompt_key):
    processor, model, digit_ids = load(model_key)
    out, t0 = [], time.time()
    for n, r in enumerate(photos, 1):
        res = score_photo(processor, model, digit_ids, open_image(r["relpath"]), prompt_key)
        out.append({**r, **res})
        print(f"\r  {label}: {n} / {len(photos)} photos  ({(time.time() - t0) / n:.1f} s each)", end="", flush=True)
    print()
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()
    return out, (time.time() - t0) / max(1, len(photos))


def summarize(name, res, sec):
    y = [r["bcs"] for r in res]
    p = [r["pred"] for r in res]
    m = metrics(y, p)
    spread = {k: p.count(k) for k in sorted(set(p))}
    s = [r["score"] for r in res]
    print(f"  {name:4} kappa {m['qwk']:.2f}  MAE {m['mae']:.2f}  exact {m['exact']:.2f}  mean pred "
          f"{sum(p) / len(p):.2f} (labels {sum(y) / len(y):.2f})  {sec:.1f} s/photo  failed {sum(r['failed'] for r in res)}\n"
          f"       predictions {spread}  continuous score {min(s):.2f} to {max(s):.2f}, "
          f"rank vs labels rho {spearman(y, s):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pilot", action="store_true", help="20 validation photos instead of the test set")
    ap.add_argument("--models", nargs="+", choices=list(MODELS), default=["2b", "4b"], help="models for --pilot")
    ap.add_argument("--model", choices=list(MODELS), default="4b", help="model for the full test run")
    ap.add_argument("--prompt", choices=list(PROMPTS), default="reason_first")
    args = ap.parse_args()
    rows = load_dataset()
    fields = ["image_id", "bcs", "coat", "view", "pred", "score", "digit_mass", "failed", "reason", "raw"]
    if args.pilot:
        val = sorted((r for r in rows if r["split"] == "val"), key=lambda r: r["image_id"])[:20]
        results = {}
        for key in args.models:
            res, sec = run(key, val, f"pilot {key} {args.prompt}", args.prompt)
            write_csv(RESULTS / f"pilot_c3_{key}_{args.prompt}.csv", [{k: r[k] for k in fields} for r in res], fields)
            results[key] = (res, sec)
        print(f"\nPilot, {args.prompt} prompt, 20 validation photos (small sample: look for spread, not a kappa winner):")
        for key, (res, sec) in results.items():
            summarize(key, res, sec)
        last = args.models[-1]
        print(f"\nExample reasons ({last}):")
        for r in results[last][0][:6]:
            print(f"  label {r['bcs']} pred {r['pred']}: {r['reason']}")
        print("\nNext: python src/04_vlm_zeroshot.py --model <2b or 4b>")
        return
    test = [r for r in rows if r["split"] == "test"]
    res, sec = run(args.model, test, f"test {args.model} {args.prompt}", args.prompt)
    write_preds(f"c3_{args.prompt}", test, [r["pred"] for r in res], [r["score"] for r in res])
    write_csv(RESULTS / f"reasons_c3_{args.prompt}.csv", [{k: r[k] for k in fields} for r in res], fields)
    with open(RESULTS / f"c3_{args.prompt}_run.json", "w") as f:
        json.dump({"model": MODELS[args.model], "device": DEVICE, "sec_per_photo": round(sec, 2),
                   "prompt": PROMPTS[args.prompt][0], "prefill": PROMPTS[args.prompt][1]}, f, indent=2)
    summarize(args.model, res, sec)
    print(f"Wrote results/preds_c3_{args.prompt}.csv. Now run: python src/09_evaluate.py")


if __name__ == "__main__":
    main()
