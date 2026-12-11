#!/usr/bin/env python3
"""Download Oxford-IIIT Pet, keep the cat photos, add your own photos, and build the labeling manifest.

Run from the chonk-o-meter-2 folder:
    python3 label_tool/prepare_photos.py                 # first run: download (~790 MB) + build manifest
    python3 label_tool/prepare_photos.py --no-download   # rebuild manifest only (e.g., after adding own photos)

Standard library only. Image ids are hashes of the file path, so they stay stable when you add photos,
and they hide the breed name while you label (the breed is in the file name and could bias your score).
"""
import argparse
import csv
import hashlib
import random
import shutil
import sys
import tarfile
import urllib.request
from collections import Counter
from pathlib import Path

URL = "https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz"
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "images.tar.gz"
OXFORD_DIR = ROOT / "data" / "images" / "oxford"
OWN_DIR = ROOT / "data" / "images" / "own"
MANIFEST = ROOT / "data" / "manifest.csv"
FIELDS = ["image_id", "relpath", "source", "breed", "coat_default", "sampled", "order"]

# The 12 cat breeds in Oxford-IIIT Pet (cat file names start with a capital letter; dog names are lowercase).
COAT = {"Maine_Coon": "long", "Persian": "long", "Ragdoll": "long", "Birman": "long",
        "Sphynx": "hairless",
        "Abyssinian": "short", "Bengal": "short", "Bombay": "short", "British_Shorthair": "short",
        "Egyptian_Mau": "short", "Russian_Blue": "short", "Siamese": "short"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp"}


def image_id(relpath):
    return "img_" + hashlib.sha1(relpath.encode()).hexdigest()[:10]


def order_key(iid):
    return hashlib.sha1((iid + ":order").encode()).hexdigest()[:12]


def download():
    if RAW.exists() and RAW.stat().st_size > 700_000_000:
        print(f"Already downloaded: {RAW.relative_to(ROOT)}")
        return
    RAW.parent.mkdir(parents=True, exist_ok=True)
    part = RAW.with_name(RAW.name + ".part")
    print(f"Downloading {URL} (~790 MB) ...")

    def hook(blocks, block_size, total):
        if total > 0:
            done = min(blocks * block_size, total)
            print(f"\r  {done / 1e6:,.0f} / {total / 1e6:,.0f} MB", end="", flush=True)

    try:
        urllib.request.urlretrieve(URL, part, hook)
    except Exception as e:  # noqa: BLE001
        print(f"\nDownload failed: {e}")
        print("Fallback: download it with curl, then run this script again:")
        print(f'  mkdir -p data/raw && curl -L -o data/raw/images.tar.gz "{URL}"')
        sys.exit(1)
    print()
    part.replace(RAW)


def extract():
    OXFORD_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(RAW) as tar:
        for m in tar:
            name = Path(m.name).name
            if not m.isfile() or Path(name).suffix.lower() != ".jpg":
                continue
            breed = name.rsplit("_", 1)[0]
            if breed not in COAT:  # dog photo
                continue
            dest = OXFORD_DIR / name
            if not dest.exists():
                with tar.extractfile(m) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
            n += 1
    print(f"Cat photos available: {n} in {OXFORD_DIR.relative_to(ROOT)}")


def build_manifest(per_breed, seed):
    rng = random.Random(seed)
    by_breed = {}
    for p in sorted(OXFORD_DIR.glob("*.jpg")):
        breed = p.name.rsplit("_", 1)[0]
        if breed in COAT:
            by_breed.setdefault(breed, []).append(p)
    rows = []
    for breed in sorted(by_breed):
        files = by_breed[breed]
        chosen = set(rng.sample(files, min(per_breed, len(files))))
        for p in files:
            rel = p.relative_to(ROOT).as_posix()
            rows.append({"relpath": rel, "source": "oxford", "breed": breed,
                         "coat_default": COAT[breed], "sampled": int(p in chosen)})
    if OWN_DIR.exists():
        own_all = sorted(p for p in OWN_DIR.rglob("*") if p.is_file())
        heic = [p for p in own_all if p.suffix.lower() in {".heic", ".heif"}]
        if heic:
            print(f"Skipped {len(heic)} HEIC photo(s) in data/images/own: browsers can't show HEIC. "
                  "Export them as JPEG (Photos > File > Export, or iPhone camera setting 'Most Compatible').")
        for p in own_all:
            if p.suffix.lower() in IMG_EXT:
                rows.append({"relpath": p.relative_to(ROOT).as_posix(), "source": "own", "breed": "",
                             "coat_default": "", "sampled": 1})
    for r in rows:
        r["image_id"] = image_id(r["relpath"])
        r["order"] = order_key(r["image_id"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["order"]))
    sampled = [r for r in rows if r["sampled"] == 1]
    print(f"Manifest: {MANIFEST.relative_to(ROOT)} ({len(sampled)} photos to label)")
    counts = Counter(r["breed"] or "(your own photos)" for r in sampled)
    for breed, c in sorted(counts.items()):
        print(f"  {breed:<20} {c:>4}  coat: {COAT.get(breed, 'you pick')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-breed", type=int, default=40, help="photos sampled per breed (default 40 -> 480 total)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-download", action="store_true", help="skip download/extract; rebuild the manifest only")
    args = ap.parse_args()
    if not args.no_download:
        download()
        extract()
    elif not OXFORD_DIR.exists():
        print("No Oxford photos yet: run once without --no-download first.")
    build_manifest(args.per_breed, args.seed)


if __name__ == "__main__":
    main()
