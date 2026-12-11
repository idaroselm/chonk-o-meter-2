"""Chonk-O-meter 2.0 demo: three ways to score a cat photo on the 9-point Body Condition Score (BCS).

  1. The old chonk-o-meter: CLIP zero-shot, "chubby" vs. "skinny" prompts (condition 1a)
  2. Qwen3-VL-4B-Instruct, untrained, with the vet rubric (condition 3, score first)
  3. The same Qwen3-VL-4B with the LoRA adapter trained on my labels (condition 4, seed 0)

Run locally from the project folder:   python app/app.py      (then open http://127.0.0.1:7860)
UI test without models:                CHONK_MOCK=1 python app/app.py
Photos are processed in memory and never saved.
"""
import json
import os
import re
from bisect import bisect_right
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
CLIP_CFG = json.load(open(HERE / "assets" / "clip.json"))
VLM_CFG = json.load(open(HERE / "assets" / "prompt.json"))
MOCK = os.environ.get("CHONK_MOCK") == "1"
NAMES = {1: "Emaciated", 2: "Very thin", 3: "Thin", 4: "Lean", 5: "Ideal", 6: "Slightly overweight",
         7: "Overweight", 8: "Obese", 9: "Severely obese"}

# Hugging Face ZeroGPU: a GPU is attached only while a @spaces.GPU function runs (same setup as Mild vs. Wild).
# Locally, or without the `spaces` package, the decorator does nothing.
try:
    import spaces
    ON_ZEROGPU = os.environ.get("SPACES_ZERO_GPU", "").lower() in ("1", "t", "true")
except ImportError:
    spaces, ON_ZEROGPU = None, False
gpu = spaces.GPU(duration=60) if ON_ZEROGPU else (lambda f: f)

if not MOCK:
    import open_clip
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    DEVICE = "cuda" if (ON_ZEROGPU or torch.cuda.is_available()) else ("mps" if torch.backends.mps.is_available() else "cpu")
    DTYPE = torch.bfloat16 if DEVICE in ("cuda", "mps") else torch.float32
    print(f"Loading models on {DEVICE} ...", flush=True)

    clip_model, _, clip_pre = open_clip.create_model_and_transforms(CLIP_CFG["model"], pretrained=CLIP_CFG["pretrained"])
    clip_model = clip_model.eval().to(DEVICE)
    _tok = open_clip.get_tokenizer(CLIP_CFG["model"])
    with torch.no_grad():
        _g = []
        for prompts in (CLIP_CFG["chubby"], CLIP_CFG["skinny"]):
            t = clip_model.encode_text(_tok(prompts).to(DEVICE)).float()
            t = t / t.norm(dim=-1, keepdim=True)
            g = t.mean(0)
            _g.append(g / g.norm())
        CLIP_GROUPS = torch.stack(_g)
        CLIP_SCALE = float(clip_model.logit_scale.exp())

    processor = AutoProcessor.from_pretrained(VLM_CFG["model"])
    # Build on the CPU, attach the LoRA adapter there, then move the whole model in one step. ZeroGPU has no GPU at
    # startup: .to("cuda") is deferred, but reading the adapter file straight onto the GPU fails.
    base = AutoModelForImageTextToText.from_pretrained(VLM_CFG["model"], dtype=DTYPE).eval()
    vlm = PeftModel.from_pretrained(base, str(HERE / "adapter"), torch_device="cpu").to(DEVICE).eval()
    DIGITS = [processor.tokenizer.encode(d, add_special_tokens=False)[0] for d in "123456789"]
    TEXT = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_CFG["prompt"]}]}],
        tokenize=False, add_generation_prompt=True) + VLM_CFG["prefill"]
    print("Ready.", flush=True)


def clip_to_bcs(chonk):
    return CLIP_CFG["levels"][bisect_right(CLIP_CFG["cuts"], chonk)]


@gpu
def run_models(img):
    """Returns (clip chonk 0-100, untrained digit probs, LoRA digit probs, LoRA note)."""
    if MOCK:  # deterministic fake numbers for testing the interface
        s = (img.width * 31 + img.height) % 97
        p0 = [0.01] * 4 + [0.92] + [0.01] * 4
        k = 4 + s % 4
        p1 = [0.02] * 9
        p1[k - 1] = 0.84
        return float(s), p0, p1, "Rounded belly and a waist that is hard to see from this angle."
    with torch.no_grad():
        f = clip_model.encode_image(clip_pre(img).unsqueeze(0).to(DEVICE)).float()
        f = f / f.norm(dim=-1, keepdim=True)
        chonk = float(torch.softmax(CLIP_SCALE * f @ CLIP_GROUPS.T, -1)[0, 0]) * 100

        inputs = processor(text=[TEXT], images=[img], return_tensors="pt").to(DEVICE)

        def probs():
            out = vlm(**inputs)
            return torch.softmax(out.logits[0, -1, DIGITS].float(), -1).cpu().tolist()

        with vlm.disable_adapter():
            p0 = probs()
        p1 = probs()
        pred = 1 + max(range(9), key=lambda k: p1[k])
        # the trained model's own continuation after its score: a note written after scoring, not how it scored
        inputs2 = processor(text=[TEXT + str(pred)], images=[img], return_tensors="pt").to(DEVICE)
        out = vlm.generate(**inputs2, max_new_tokens=70, do_sample=False)
        cont = processor.batch_decode(out[:, inputs2["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r'"reason"\s*:\s*"([^"]*)', cont)
    return chonk, p0, p1, (m.group(1).strip() if m else "")


def scale_html(score, probs=None):
    cells = []
    for k in range(1, 10):
        on = k == score
        bar = ""
        if probs is not None:
            h = max(2, round(probs[k - 1] * 44))
            bar = (f"<div style='height:46px;display:flex;align-items:flex-end;justify-content:center'>"
                   f"<div style='width:60%;height:{h}px;border-radius:4px 4px 0 0;"
                   f"background:{'#257de0' if on else '#c9d6e6'}'></div></div>")
        cells.append(
            f"<div style='flex:1;text-align:center'>{bar}"
            f"<div style='padding:4px 0;border-radius:6px;font-weight:{700 if on else 400};"
            f"background:{'#257de0' if on else '#f1f1f1'};color:{'#fff' if on else '#555'}'>{k}</div></div>")
    band = ("<div style='display:flex;font-size:11px;color:#777;margin-top:4px'>"
            "<div style='flex:3'>under ideal</div><div style='flex:2;text-align:center'>ideal</div>"
            "<div style='flex:4;text-align:right'>over ideal</div></div>")
    return f"<div style='display:flex;gap:4px'>{''.join(cells)}</div>{band}"


def card(title, subtitle, score, extra="", probs=None):
    return (f"<div style='border:1px solid #e3e3e3;border-radius:10px;padding:14px 16px;margin-bottom:12px'>"
            f"<div style='font-weight:600;font-size:15px'>{title}</div>"
            f"<div style='font-size:12.5px;color:#666;margin-bottom:8px'>{subtitle}</div>"
            f"<div style='font-size:26px;font-weight:700;margin-bottom:8px'>BCS {score} "
            f"<span style='font-size:16px;font-weight:500;color:#444'>· {NAMES[score]}</span></div>"
            f"{scale_html(score, probs)}{extra}</div>")


def predict(img):
    if img is None:
        return "<p style='color:#666'>Upload a photo of a cat, or pick an example.</p>"
    img = img.convert("RGB")
    img.thumbnail((VLM_CFG["max_side"], VLM_CFG["max_side"]))
    chonk, p0, p1, note = run_models(img)
    b_clip = clip_to_bcs(chonk)
    b0 = 1 + max(range(9), key=lambda k: p0[k])
    b1 = 1 + max(range(9), key=lambda k: p1[k])
    html = card("1 · Old chonk-o-meter (CLIP, zero-shot)", f"\"chubby cat\" vs. \"skinny cat\": chonk score "
                f"{chonk:.0f} / 100, mapped to the BCS scale", b_clip)
    html += card("2 · Qwen3-VL-4B, untrained", f"reads the vet rubric; {p0[b0 - 1]:.0%} sure. "
                 "On test photos it answered 5 for 96 of 98.", b0, probs=p0)
    note_html = (f"<div style='margin-top:10px;font-size:13px;color:#333'><b>Model's note</b> "
                 f"<span style='color:#888'>(written after scoring)</span>: {note}</div>") if note else ""
    html += card("3 · Qwen3-VL-4B + LoRA (trained on my 198 labeled photos)",
                 f"{p1[b1 - 1]:.0%} sure", b1, extra=note_html, probs=p1)
    return html


OWN = sorted(str(p) for p in (HERE / "examples" / "own").glob("*.jpg"))
OXFORD = sorted(str(p) for p in (HERE / "examples" / "oxford").glob("*.jpg"))
FORCE_LIGHT = "() => { document.body.classList.remove('dark'); }"   # cards are styled for a light page
# Gradio's bundled Source Sans Pro subset renders some capitals (e.g. the B in "BCS") small; use the system font.
SYSTEM_FONT = (".gradio-container, .gradio-container * { font-family: -apple-system, BlinkMacSystemFont, "
               "'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif !important; }")
with gr.Blocks(title="Chonk-O-meter 2.0") as demo:
    gr.Markdown("# Chonk-O-meter 2.0\nHow would three models score this cat on the veterinary 9-point "
                "**Body Condition Score** (1 emaciated, 5 ideal, 9 severely obese)?")
    with gr.Row():
        with gr.Column(scale=4):
            inp = gr.Image(type="pil", label="Cat photo", height=380)
            btn = gr.Button("Score this cat", variant="primary")
            if OWN:
                gr.Examples(OWN, inputs=inp, label="My cats (new photos the models never saw)")
            if OXFORD:
                gr.Examples(OXFORD, inputs=inp, label="Test photos (Oxford-IIIT Pet, CC BY-SA 4.0)")
        with gr.Column(scale=5):
            out = gr.HTML("<p style='color:#666'>Upload a photo of a cat, or pick an example.</p>")
    gr.Markdown("<small>A visual estimate for curiosity, not a health assessment: veterinarians also score body "
                "condition by touch, and these models learned from one person's labels of 328 photos. House cats "
                "only. Photos are processed in memory and never saved. DS 5690 final project, Ida Metiam.</small>")
    btn.click(predict, inp, out)
    inp.change(predict, inp, out)

if __name__ == "__main__":
    try:
        demo.launch(js=FORCE_LIGHT, css=SYSTEM_FONT)   # Gradio 6: page scripts and CSS go to launch()
    except TypeError:
        demo.launch()                 # older Gradio
