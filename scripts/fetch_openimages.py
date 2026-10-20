#!/usr/bin/env python3
"""
Builds a real-photo evaluation set from the Open Images V7 validation split, class "Vehicle registration plate"
(/m/01jfm_), in the layout lpdetector.tools.Dataset expects:

    <out>/positive/<id>.jpg + <id>.txt   YOLO labels (class cx cy w h, normalised), largest plate first
    <out>/negative/<id>.jpg              human-verified "no plate" images (image-level label confidence 0)
    <out>/manifest.csv                   per-image selection data (size, plate count, aspect of the largest plate)
    <out>/ATTRIBUTION.csv                Flickr source, author and licence of every image (CC BY 2.0)

    python -I scripts/fetch_openimages.py --out data/real [--cache data/openimages] [--min-aspect 0]

Selection:
  - positive: at least one plate box; no box flagged IsGroupOf (one box over several plates) or IsDepiction
    (drawings, toys); all plate boxes are labelled, so a confident box elsewhere is a real false alarm;
  - negative: plate label human-verified absent and no plate box;
  - only images with Rotation 0 in the image list and no EXIF rotation (ImageIO ignores EXIF orientation),
    3-channel or greyscale baseline/progressive JPEG.
  --min-aspect drops positives whose largest plate box is narrower than that (pixel width / height); 3.0 keeps the
  long European/UK 520x110 mm format and removes 2:1 North American and square plates.

Plates come from many countries (Flickr photos); Open Images has no country label.
Annotations: CC BY 4.0 (Google). Images: listed as CC BY 2.0 by their authors, see ATTRIBUTION.csv.
Standard library only.
"""
import argparse
import concurrent.futures
import csv
import os
import shutil
import struct
import sys
import time
import urllib.request

PLATE = "/m/01jfm_"
ANNOTATIONS = {
    "bbox": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "labels": "https://storage.googleapis.com/openimages/v5/validation-annotations-human-imagelabels-boxable.csv",
    "images": "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
}
IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{}.jpg"


def fetch(url, path, retries=3):
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    tmp = path + ".part"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(tmp, path)
            return path
        except OSError as e:
            if attempt == retries - 1:
                print(f"  failed {url}: {e}", file=sys.stderr)
                return None
            time.sleep(2 * (attempt + 1))


def jpeg_info(path):
    """(width, height, components, exif_orientation) from the JPEG header; None if not a readable JPEG."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:2] != b"\xff\xd8":
        return None
    i, orientation = 2, 1
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        seg_len = struct.unpack(">H", data[i + 2:i + 4])[0]
        seg = data[i + 4:i + 2 + seg_len]
        if marker == 0xE1 and seg[:6] == b"Exif\x00\x00":
            orientation = exif_orientation(seg[6:]) or 1
        if marker in (0xC0, 0xC1, 0xC2):  # baseline, extended, progressive (8-bit)
            h, w = struct.unpack(">HH", seg[1:5])
            return w, h, seg[5], orientation
        if marker in (0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return None  # lossless / hierarchical / arithmetic: not supported by ImageIO
        i += 2 + seg_len
    return None


def exif_orientation(tiff):
    try:
        endian = "<" if tiff[:2] == b"II" else ">"
        ifd = struct.unpack(endian + "I", tiff[4:8])[0]
        count = struct.unpack(endian + "H", tiff[ifd:ifd + 2])[0]
        for k in range(count):
            e = ifd + 2 + 12 * k
            tag, typ = struct.unpack(endian + "HH", tiff[e:e + 4])
            if tag == 0x0112:
                return struct.unpack(endian + "H", tiff[e + 8:e + 10])[0]
    except struct.error:
        pass
    return None


def link(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real")
    ap.add_argument("--cache", default="data/openimages", help="downloaded annotations and images")
    ap.add_argument("--min-aspect", type=float, default=0.0, help="min pixel aspect of the largest plate box")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    ann_dir = os.path.join(args.cache, "annotations")
    img_dir = os.path.join(args.cache, "validation")
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    files = {k: fetch(u, os.path.join(ann_dir, u.rsplit("/", 1)[1])) for k, u in ANNOTATIONS.items()}
    if None in files.values():
        sys.exit("annotation download failed")

    boxes, bad = {}, set()
    with open(files["bbox"], newline="") as f:
        for r in csv.DictReader(f):
            if r["LabelName"] != PLATE:
                continue
            if r["IsGroupOf"] == "1" or r["IsDepiction"] == "1":
                bad.add(r["ImageID"])
            boxes.setdefault(r["ImageID"], []).append(
                tuple(float(r[k]) for k in ("XMin", "XMax", "YMin", "YMax")))
    verified_absent = set()
    with open(files["labels"], newline="") as f:
        for r in csv.DictReader(f):
            if r["LabelName"] == PLATE and r["Confidence"] == "0":
                verified_absent.add(r["ImageID"])
    meta = {}
    with open(files["images"], newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            meta[r["ImageID"]] = r

    upright = {i for i, m in meta.items() if m["Rotation"] in ("0", "0.0")}
    pos_ids = sorted(i for i in boxes if i not in bad and i in upright)
    neg_ids = sorted(i for i in verified_absent if i not in boxes and i in upright)
    print(f"plate images {len(boxes)}, group-of/depiction {len(bad)}, not upright "
          f"{len([i for i in boxes if i not in bad and i not in upright])} -> positives {len(pos_ids)}")
    print(f"verified plate-free {len(verified_absent)} -> negatives {len(neg_ids)}")

    def download(image_id):
        return image_id, fetch(IMAGE_URL.format(image_id), os.path.join(img_dir, image_id + ".jpg"))

    with concurrent.futures.ThreadPoolExecutor(args.workers) as ex:
        paths = dict(ex.map(download, pos_ids + neg_ids))

    for sub in ("positive", "negative"):
        d = os.path.join(args.out, sub)
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(d)
    manifest = [["image", "label", "width", "height", "plates", "largest_plate_px", "largest_plate_aspect", "kept", "reason"]]
    attribution = [["image", "label", "original_url", "landing_url", "author", "license"]]
    kept = {"positive": 0, "negative": 0}
    for label, ids in (("positive", pos_ids), ("negative", neg_ids)):
        for image_id in ids:
            path = paths.get(image_id)
            info = jpeg_info(path) if path else None
            reason = ""
            if info is None:
                reason = "download failed or unsupported JPEG"
            elif info[3] != 1:
                reason = f"EXIF orientation {info[3]}"
            elif info[2] not in (1, 3):
                reason = f"{info[2]} colour components"
            w, h = (info[0], info[1]) if info else (0, 0)
            plates = sorted(boxes.get(image_id, []), key=lambda b: -(b[1] - b[0]) * (b[3] - b[2]))
            px, aspect = 0.0, 0.0
            if plates:
                x0, x1, y0, y1 = plates[0]
                px = (x1 - x0) * w
                aspect = px / max(1e-6, (y1 - y0) * h)
                if not reason and aspect < args.min_aspect:
                    reason = f"largest plate aspect {aspect:.2f} < {args.min_aspect}"
            manifest.append([image_id, label, w, h, len(plates), f"{px:.1f}", f"{aspect:.3f}", str(not reason), reason])
            if reason:
                continue
            kept[label] += 1
            dst = os.path.join(args.out, label, image_id + ".jpg")
            link(path, dst)
            if plates:
                with open(os.path.join(args.out, label, image_id + ".txt"), "w") as f:
                    for x0, x1, y0, y1 in plates:
                        f.write(f"0 {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n")
            m = meta[image_id]
            attribution.append([image_id, label, m["OriginalURL"], m["OriginalLandingURL"], m["Author"], m["License"]])

    for name, rows in (("manifest.csv", manifest), ("ATTRIBUTION.csv", attribution)):
        with open(os.path.join(args.out, name), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
    print(f"written to {args.out}: {kept['positive']} positive, {kept['negative']} negative "
          f"({sum(1 for r in manifest[1:] if r[7] == 'False')} skipped, see manifest.csv)")


if __name__ == "__main__":
    main()
