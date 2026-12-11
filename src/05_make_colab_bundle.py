"""Pack what the Colab LoRA notebook needs into colab_bundle.zip (~35 MB): the 328 scored photos,
labels, splits, manifest rows for those photos, and the shared code (common.py, the condition 3 prompt).
    python3 src/05_make_colab_bundle.py
Upload colab_bundle.zip to Colab (Files panel) or to Google Drive at MyDrive/chonk-o-meter-2/.
"""
import csv
import io
import zipfile

from common import DATA, ROOT, load_dataset, read_csv

rows = load_dataset()
keep = {r["image_id"] for r in rows}
manifest = [m for m in read_csv(DATA / "manifest.csv") if m["image_id"] in keep]
buf = io.StringIO()
w = csv.DictWriter(buf, fieldnames=list(manifest[0].keys()))
w.writeheader()
w.writerows(manifest)
out = ROOT / "colab_bundle.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("data/manifest.csv", buf.getvalue())
    for name in ("labels.csv", "splits.csv"):
        z.write(DATA / name, f"data/{name}")
    for r in rows:
        z.write(ROOT / r["relpath"], r["relpath"])
    for name in ("common.py", "04_vlm_zeroshot.py"):
        z.write(ROOT / "src" / name, f"src/{name}")
print(f"Wrote {out.name}: {len(rows)} photos, {out.stat().st_size / 1e6:.1f} MB")
