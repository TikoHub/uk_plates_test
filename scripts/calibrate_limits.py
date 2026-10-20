#!/usr/bin/env python3
"""
Calibrates the operating limits from a joint condition sweep.

Input: joint.csv written by `gradlew sweep` (one row per randomly degraded positive, with the conditions
measured on the ground-truth plate and whether the detector found it).

Greedy search: start with every sample inside the envelope, then repeatedly tighten the single limit whose
next step removes the most misses per removed sample, until recall inside the envelope reaches --target; then
relax limits again where that adds samples without dropping below the target.
The result is the largest (greedy) envelope in which the detector meets the target on this data. Limits the data
does not constrain are flagged with the range the inside samples actually cover.

    python scripts/calibrate_limits.py build/reports/sweep-onnx/joint.csv [more joint.csv ...] --target 0.98

Standard library only.
"""
import argparse
import csv

# (csv column, limit name in lpd.properties, direction, candidate values)
#   direction "min": inside when value >= limit;  "max": inside when value <= limit
def frange(a, b, step):
    out, v = [], a
    while v <= b + 1e-9:
        out.append(round(v, 4))
        v += step
    return out

# Size limits are checked the way QualityGate does with minPlateWidthPx == minPlateDetectorWidthPx: in source
# pixels, or in detector-input pixels when the detector downsizes the image (scale < 1), whichever is smaller.
METRICS = [
    ("width_eff", "minPlateWidthPx", "min", [40, 48, 56, 64, 72, 80, 90, 100, 110, 120, 140, 160]),
    ("char_h_eff", "minCharHeightPx", "min", [6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20]),
    ("chars", "minVisibleChars", "min", [2, 3, 4, 5, 6, 7]),
    ("michelson", "minMichelsonContrast", "min", frange(0.10, 0.60, 0.05)),
    ("luma_delta", "minLumaDelta", "min", frange(20, 160, 10)),
    ("bg_luma", "minPlateBackgroundLuma", "min", frange(20, 140, 10)),
    ("blur_stroke", "maxBlurToStroke", "max", frange(0.30, 1.20, 0.05)),
    ("glare", "maxGlareFraction", "max", frange(0.0, 0.40, 0.025)),
    ("roll", "maxRollDeg", "max", frange(5, 30, 2.5)),
    ("yaw", "maxYawDeg", "max", frange(10, 70, 5)),
    ("pitch", "maxPitchDeg", "max", frange(10, 60, 5)),
    ("img_blur_rel", "maxGlobalBlurToStroke", "max", frange(0.3, 3.0, 0.1)),
    ("noise", "maxNoiseSigma", "max", frange(3, 25, 1)),
    ("saturated", "maxSaturatedFraction", "max", frange(0.05, 0.60, 0.05)),
    ("mean_luma", "minMeanLuma", "min", frange(5, 60, 5)),
    ("mean_luma_hi", "maxMeanLuma", "max", frange(120, 220, 10)),
    ("frame_fraction", "maxFrameFraction", "max", frange(0.3, 1.0, 0.05)),
]

STROKE_TO_PLATE_WIDTH = 14.0 / 520.0


def value(row, col, limits):
    # The global blur limit is a multiple of the stroke of a minimum-width plate, so the measured ratio depends on
    # the width limit under test (not on the one in force when the sweep ran): sigma * min(1, s) / (stroke * width).
    if col == "img_blur_rel":
        return row["img_blur_g"] / max(limits["width_eff"], 1e-6)
    return row[col]


def inside(row, limits):
    for col, _, direction, _ in METRICS:
        v = value(row, col, limits)
        lim = limits[col]
        if direction == "min" and v < lim:
            return False
        if direction == "max" and v > lim:
            return False
    return True


def stats(rows, limits):
    ins = [r for r in rows if inside(r, limits)]
    hits = sum(1 for r in ins if r["found"])
    return len(ins), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="+", help="one or more joint.csv files (pooled)")
    ap.add_argument("--target", type=float, default=0.98, help="required recall inside the envelope")
    ap.add_argument("--min-inside", type=int, default=100, help="stop before the envelope gets smaller than this")
    args = ap.parse_args()

    rows = []
    for path in args.csv:
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                row = {k: float(v) for k, v in r.items() if k not in ("verdict", "found")}
                row["found"] = r["found"] == "true"
                row["verdict"] = r["verdict"]
                scale = min(1.0, row["detector_width_px"] / row["width_px"]) if row["width_px"] > 0 else 1.0
                row["width_eff"] = row["width_px"] * scale
                row["char_h_eff"] = row["char_h"] * scale
                row["img_blur_g"] = row["img_blur_px"] * scale / STROKE_TO_PLATE_WIDTH
                row["mean_luma_hi"] = row["mean_luma"]
                rows.append(row)

    # Loosest candidate that keeps every sample inside.
    limits = {}
    for col, _, direction, cands in METRICS:
        values = [value(r, col, limits) for r in rows]
        limits[col] = min(min(cands), min(values)) if direction == "min" else max(max(cands), max(values))

    n, hits = stats(rows, limits)
    print(f"all samples: {n}, recall {hits / n:.4f}")
    while n > args.min_inside and hits / n < args.target:
        # Best single cut over all metrics and all tighter candidate values: most misses removed per sample.
        best = None
        for col, _, direction, cands in METRICS:
            cur = limits[col]
            for step in [c for c in cands if (c > cur if direction == "min" else c < cur)]:
                trial = dict(limits)
                trial[col] = step
                n2, h2 = stats(rows, trial)
                removed = n - n2
                if removed == 0 or n2 < args.min_inside:
                    continue
                misses_removed = (n - hits) - (n2 - h2)
                score = (misses_removed / removed, -removed)
                if best is None or score > best[0]:
                    best = (score, col, step, n2, h2)
        if best is None or best[0][0] <= (n - hits) / n:
            break  # no cut improves recall
        _, col, step, n, hits = best
        limits[col] = step
        print(f"tighten {col:>15} -> {step:<8} inside {n:5d}  recall {hits / n:.4f}")

    # Early cuts are taken while recall is far below the target and can be undone once later cuts have removed
    # the same misses: relax the limit that adds the most samples while recall stays at the target.
    while hits / n >= args.target:
        best = None
        for col, _, direction, cands in METRICS:
            cur = limits[col]
            for step in [c for c in cands if (c < cur if direction == "min" else c > cur)]:
                trial = dict(limits)
                trial[col] = step
                n2, h2 = stats(rows, trial)
                if n2 > n and h2 / n2 >= args.target and (best is None or n2 > best[2]):
                    best = (col, step, n2, h2)
        if best is None:
            break
        col, step, n, hits = best
        limits[col] = step
        print(f"relax   {col:>15} -> {step:<8} inside {n:5d}  recall {hits / n:.4f}")

    print()
    print(f"Envelope: {n} of {len(rows)} samples inside ({n / len(rows):.1%}), recall {hits / n:.4f}")
    silent = sum(1 for r in rows if not inside(r, limits) and r["verdict"] == "NO_PLATE")
    outside = len(rows) - n
    if outside:
        print(f"Outside: {outside} samples, silent misses (NO_PLATE) {silent / outside:.1%}")
    print()
    # The guarantee holds only as far as the inside samples reach, so their range is printed next to each limit.
    # "unconstrained": no sample lies beyond the limit, the data say nothing about where it should be.
    ins = [r for r in rows if inside(r, limits)]
    print("# limits for lpd.properties")
    for col, name, direction, _ in METRICS:
        values = sorted(value(r, col, limits) for r in ins)
        observed = values[0] if direction == "min" else values[-1]
        p95 = values[len(values) // 20] if direction == "min" else values[-1 - len(values) // 20]
        loosest = dict(limits)
        loosest[col] = float("-inf") if direction == "min" else float("inf")
        free = stats(rows, loosest)[0] == n
        note = f"   # {'unconstrained; ' if free else ''}inside samples reach {observed:.4g} (95 % within {p95:.4g})"
        print(f"limits.{name}={limits[col]}{note}")
        if name == "minPlateWidthPx":
            print(f"limits.minPlateDetectorWidthPx={limits[col]}")


if __name__ == "__main__":
    main()
