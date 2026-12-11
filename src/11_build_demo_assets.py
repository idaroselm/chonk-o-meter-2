"""Copy what the demo app needs into app/, so app/ is self-contained (it can be pushed as a Hugging Face Space):
  app/assets/clip.json    CLIP prompt groups + the quantile cuts that map the 0-100 chonk score to BCS (train+val only)
  app/assets/prompt.json  the score-first rubric prompt and prefill used in conditions 3 and 4
  app/adapter/            the condition 4 LoRA adapter (seed 0)
  app/examples/oxford/    two clear test photos (Oxford-IIIT Pet, CC BY-SA 4.0) for the example buttons
  app/examples/own/       my own cat photos from data/images/demo_raw/, with metadata (incl. GPS) removed
    python src/11_build_demo_assets.py      (after src/03_clip.py and the Colab run)
"""
import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np

from common import RESULTS, ROOT, load_dataset

APP = ROOT / "app"


def load_module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


clip = load_module("clip03", "03_clip.py")
zs = load_module("zs04", "04_vlm_zeroshot.py")

# CLIP chonk scores for train+val photos, from the cached embeddings, to fit the same quantile mapping as condition 1a
import open_clip  # noqa: E402
import torch  # noqa: E402

rows = load_dataset()
cache = np.load(RESULTS / "clip_embeddings.npz")
emb = {i: e for i, e in zip(cache["ids"], cache["emb"])}
model, _, _ = open_clip.create_model_and_transforms(clip.MODEL, pretrained=clip.PRETRAINED)
tok = open_clip.get_tokenizer(clip.MODEL)
with torch.no_grad():
    groups = []
    for prompts in (clip.CHUBBY, clip.SKINNY):
        t = model.encode_text(tok(prompts)).float()
        t = t / t.norm(dim=-1, keepdim=True)
        g = t.mean(0)
        groups.append((g / g.norm()).numpy())
    scale = float(model.logit_scale.exp())
groups = np.stack(groups)
fit = [r for r in rows if r["split"] in ("train", "val")]
X = np.stack([emb[r["image_id"]] for r in fit])
logits = scale * X @ groups.T
chonk = 100 * np.exp(logits[:, 0]) / np.exp(logits).sum(1)
y = np.array([r["bcs"] for r in fit])
levels = np.arange(y.min(), y.max() + 1)
cum = np.cumsum([np.mean(y == k) for k in levels])[:-1]
cuts = np.quantile(chonk, cum)
(APP / "assets").mkdir(parents=True, exist_ok=True)
json.dump({"model": clip.MODEL, "pretrained": clip.PRETRAINED, "chubby": clip.CHUBBY, "skinny": clip.SKINNY,
           "levels": levels.tolist(), "cuts": [round(float(c), 4) for c in cuts]},
          open(APP / "assets" / "clip.json", "w"), indent=2)

prompt, prefill = zs.PROMPTS["score_first"]
json.dump({"model": zs.MODELS["4b"], "prompt": prompt, "prefill": prefill, "max_side": zs.MAX_SIDE},
          open(APP / "assets" / "prompt.json", "w"), indent=2)

src = ROOT / "adapters" / "c4_seed0"
dst = APP / "adapter"
dst.mkdir(exist_ok=True)
for f in ("adapter_config.json", "adapter_model.safetensors"):
    shutil.copyfile(src / f, dst / f)

# example buttons: two clear, full-body Oxford test photos chosen for clarity (not for model accuracy) ...
OXFORD_EXAMPLES = {"img_b152e4c313": "oxford_abyssinian_lean.jpg",   # short coat, side view, my label 4
                   "img_64a2bf65e9": "oxford_maine_coon_fluffy.jpg"}  # long coat, side view, my label 6
by_id = {r["image_id"]: r for r in rows}
(APP / "examples" / "oxford").mkdir(parents=True, exist_ok=True)
for iid, name in OXFORD_EXAMPLES.items():
    shutil.copyfile(ROOT / by_id[iid]["relpath"], APP / "examples" / "oxford" / name)

# ... plus my own cats: drop phone photos (JPEG, PNG or HEIC) in data/images/demo_raw/ (outside app/, never uploaded or committed).
# Cleaned copies go to app/examples/own/: rotation fixed, resized, and all metadata (including GPS) removed.
import subprocess  # noqa: E402
import tempfile  # noqa: E402

from PIL import Image, ImageOps  # noqa: E402

raw, own = ROOT / "data" / "images" / "demo_raw", APP / "examples" / "own"
raw.mkdir(parents=True, exist_ok=True)
own.mkdir(parents=True, exist_ok=True)
n_own = 0
for f in sorted(raw.iterdir()):
    ext = f.suffix.lower()
    src_path = f
    if ext in (".heic", ".heif"):  # macOS: convert with the built-in sips tool
        tmp = Path(tempfile.gettempdir()) / (f.stem + ".jpg")
        if subprocess.run(["sips", "-s", "format", "jpeg", str(f), "--out", str(tmp)], capture_output=True).returncode:
            print(f"  skipped {f.name}: could not convert HEIC (export it as JPEG instead)")
            continue
        src_path = tmp
    elif ext not in (".jpg", ".jpeg", ".png", ".webp"):
        continue
    im = ImageOps.exif_transpose(Image.open(src_path)).convert("RGB")
    im.thumbnail((1024, 1024))
    im.save(own / f"my_cat_{n_own + 1}.jpg", quality=90)  # saved without EXIF: no GPS, no camera data
    n_own += 1
print(f"Examples: {len(OXFORD_EXAMPLES)} Oxford test photos, {n_own} of my own (metadata removed)")
print("Wrote app/assets/clip.json, app/assets/prompt.json, app/adapter/, app/examples/")
print("CLIP cuts:", [round(float(c), 1) for c in cuts], "levels:", levels.tolist())
