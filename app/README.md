---
title: Chonk-O-meter 2.0
emoji: 🐈
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.31.0
app_file: app.py
pinned: false
license: cc-by-sa-4.0
short_description: Cat body-condition score from a photo, 3 models compared
---

# Chonk-O-meter 2.0 (demo)

Scores a cat photo on the veterinary 9-point Body Condition Score three ways: CLIP zero-shot (the old
chonk-o-meter), Qwen3-VL-4B-Instruct untrained, and Qwen3-VL-4B with a LoRA adapter trained on 198 labeled photos.
Part of a DS 5690 (Vanderbilt) final project; see the main repository README for methods and results.

A visual estimate for curiosity, not a health assessment. Example photos: Oxford-IIIT Pet Dataset
(Parkhi et al., 2012), CC BY-SA 4.0.

**Hardware:** Hugging Face ZeroGPU (a GPU is attached per request), or locally on a Mac (Apple GPU) or any CUDA GPU.
The 4B model is too slow on a CPU-only Space.

Run locally: `pip install -r requirements.txt gradio && python app.py`.
