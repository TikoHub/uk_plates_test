package lpdetector

import org.bytedeco.javacpp.indexer.IntIndexer
import org.bytedeco.opencv.opencv_core.Mat
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import org.bytedeco.opencv.global.opencv_core as core
import org.bytedeco.opencv.global.opencv_imgproc as imgproc

/** A connected component (bounding box + pixel count), in crop coordinates. */
internal data class Blob(val x: Int, val y: Int, val w: Int, val h: Int, val area: Int) {
    val cx: Double get() = x + w / 2.0
    val cy: Double get() = y + h / 2.0
    val fill: Double get() = area.toDouble() / (w * h)
}

/** A row of dark, similarly sized, aligned blobs: the characters of a plate (or of some other text). */
internal data class CharRow(
    val chars: List<Blob>,
    /** Character-like blobs outside the row (used to tell plates from blocks of text). */
    val others: List<Blob>,
    /** Median character height corrected for roll, px. */
    val charHeight: Double,
    val heightCv: Double,
    /** Centre line y = intercept + slope * x. */
    val slope: Double,
    val intercept: Double,
    /** Median centre-to-centre distance of neighbouring characters, px. */
    val pitch: Double,
) {
    val count: Int get() = chars.size
    val rollDeg: Double get() = Math.toDegrees(atan(slope))

    /** Pitch/height relative to the nominal UK value: < 1 means yaw, > 1 means pitch (camera above/below). */
    val pitchRatio: Double get() = if (count < 3 || charHeight <= 0) Double.NaN else (pitch / charHeight) / UkPlate.PITCH_TO_CHAR_HEIGHT

    val yawDeg: Double? get() = pitchRatio.takeUnless { it.isNaN() }?.let { if (it >= 1) 0.0 else Math.toDegrees(acos(it)) }
    val pitchDeg: Double? get() = pitchRatio.takeUnless { it.isNaN() }?.let { if (it <= 1) 0.0 else Math.toDegrees(acos(1 / it)) }

    /** Plate corners (TL, TR, BR, BL) extrapolated from the character row with UK proportions. */
    fun plateCorners(): List<Pt> {
        val n = sqrt(1 + slope * slope)
        val ux = 1 / n
        val uy = slope / n
        val vx = -uy
        val vy = ux
        val first = chars.first()
        val last = chars.last()
        val x0 = first.x.toDouble()
        val x1 = (last.x + last.w).toDouble()
        val p0x = x0
        val p0y = intercept + slope * x0
        val p1x = x1
        val p1y = intercept + slope * x1
        val rowLen = hypot(p1x - p0x, p1y - p0y)
        val margin = (UkPlate.WIDTH_MM - UkPlate.ROW_LENGTH_MM) / 2 / UkPlate.CHAR_HEIGHT_MM * charHeight
        val halfW = rowLen / 2 + margin
        val halfH = UkPlate.HEIGHT_MM / UkPlate.CHAR_HEIGHT_MM * charHeight / 2
        val cx = (p0x + p1x) / 2
        val cy = (p0y + p1y) / 2
        return listOf(
            Pt(cx - ux * halfW - vx * halfH, cy - uy * halfW - vy * halfH),
            Pt(cx + ux * halfW - vx * halfH, cy + uy * halfW - vy * halfH),
            Pt(cx + ux * halfW + vx * halfH, cy + uy * halfW + vy * halfH),
            Pt(cx - ux * halfW + vx * halfH, cy - uy * halfW + vy * halfH),
        )
    }
}

/**
 * Finds the best row of dark-on-light characters in a grayscale crop: binarise (Otsu and adaptive),
 * keep character-shaped connected components, chain horizontally aligned ones of similar height.
 * Used by the classical backend to verify candidates and by both backends to measure plate conditions.
 */
internal object CharRowAnalyzer {
    /** Largest centre distance between neighbouring row members, in character heights (nominal pitch 0.77). */
    private const val MAX_GAP = 2.6

    fun analyze(gray: Mat, minChars: Int = 4): CharRow? {
        val w = gray.cols()
        val h = gray.rows()
        if (w < 12 || h < 8) return null
        var best: CharRow? = null
        for (bin in binarizations(gray)) {
            val raw = components(bin)
            val single = raw.filter { isCharLike(it, w, h) }
            val blobs = single + raw.filter { it !in single }.flatMap { splitMerged(it, w, h, single) }.filter { isCharLike(it, w, h) }
            val row = bestRow(blobs) ?: continue
            if (best == null || rank(row) > rank(best)) best = row
        }
        return best?.takeIf { it.count >= minChars }
    }

    /** Character-shaped dark blobs (adaptive threshold), in [gray] coordinates; touching the border is allowed. */
    fun charLikeBlobs(gray: Mat): List<Blob> {
        if (gray.cols() < 12 || gray.rows() < 8) return emptyList()
        return components(binarizations(gray)[1]).filter { b ->
            val ar = b.w.toDouble() / b.h
            b.h >= 6 && b.area >= 12 && ar in 0.08..1.15 && b.fill in 0.12..0.95
        }
    }

    private fun rank(r: CharRow): Double = min(r.count, 8) - 0.5 * max(0, r.count - 8) - r.heightCv

    private fun binarizations(gray: Mat): List<Mat> {
        val otsu = Mat()
        imgproc.threshold(gray, otsu, 0.0, 255.0, imgproc.THRESH_BINARY_INV or imgproc.THRESH_OTSU)
        var block = max(11, gray.rows())
        if (block % 2 == 0) block += 1
        val adaptive = Mat()
        imgproc.adaptiveThreshold(gray, adaptive, 255.0, imgproc.ADAPTIVE_THRESH_MEAN_C, imgproc.THRESH_BINARY_INV, block, 10.0)
        return listOf(otsu, adaptive)
    }

    fun components(bin: Mat): List<Blob> {
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val n = imgproc.connectedComponentsWithStats(bin, labels, stats, centroids, 8, core.CV_32S)
        val idx = stats.createIndexer<IntIndexer>()
        // stats columns: left, top, width, height, area
        val out = (1 until n).map { i ->
            val r = i.toLong()
            Blob(idx.get(r, 0L), idx.get(r, 1L), idx.get(r, 2L), idx.get(r, 3L), idx.get(r, 4L))
        }
        idx.release()
        return out
    }

    /**
     * UK characters are monospaced (pitch 0.77 x height), so a wide blob of character height is several
     * characters fused by blur, smear or small gaps (the 11 mm gap is only ~2 px on a 100 px plate):
     * split it evenly into round(width / pitch) characters. Only done when an unmerged character of the same
     * height exists, so frames, bars and other wide dark shapes are not cut into fake characters.
     */
    private fun splitMerged(b: Blob, cropW: Int, cropH: Int, singles: List<Blob>): List<Blob> {
        val ar = b.w.toDouble() / b.h
        if (ar <= 1.15 || ar > 8.0 || b.h < 8 || b.fill < 0.25 || b.fill > 0.92) return emptyList()
        if (b.x <= 0 || b.y <= 0 || b.x + b.w >= cropW || b.y + b.h >= cropH) return emptyList()
        if (singles.none { it.h.toDouble() / b.h in 0.8..1.25 && abs(it.cy - b.cy) < 1.5 * b.h }) return emptyList()
        val k = (ar / UkPlate.PITCH_TO_CHAR_HEIGHT).roundToInt()
        if (k < 2) return emptyList()
        return (0 until k).map { i -> Blob(b.x + i * b.w / k, b.y, b.w / k, b.h, b.area / k) }
    }

    private fun isCharLike(b: Blob, cropW: Int, cropH: Int): Boolean {
        if (b.h < 6 || b.h > 0.95 * cropH || b.area < 12) return false
        val ar = b.w.toDouble() / b.h
        if (ar < 0.08 || ar > 1.15) return false
        if (b.fill < 0.12 || b.fill > 0.95) return false
        // Characters sit inside the plate: a blob touching the crop edge is background or a cut-off character.
        return b.x > 0 && b.y > 0 && b.x + b.w < cropW && b.y + b.h < cropH
    }

    private fun median(v: List<Double>): Double {
        val s = v.sorted()
        return if (s.size % 2 == 1) s[s.size / 2] else (s[s.size / 2 - 1] + s[s.size / 2]) / 2
    }

    /** Least-squares line through blob centres: returns (intercept, slope). */
    private fun fitLine(bs: List<Blob>): Pair<Double, Double> {
        if (bs.size == 1) return bs[0].cy to 0.0
        val mx = bs.sumOf { it.cx } / bs.size
        val my = bs.sumOf { it.cy } / bs.size
        var sxx = 0.0
        var sxy = 0.0
        for (b in bs) {
            sxx += (b.cx - mx) * (b.cx - mx)
            sxy += (b.cx - mx) * (b.cy - my)
        }
        val slope = if (sxx < 1e-9) 0.0 else sxy / sxx
        return (my - slope * mx) to slope
    }

    private fun bestRow(cands: List<Blob>): CharRow? {
        if (cands.size < 2) return null
        val sorted = cands.sortedBy { it.cx }
        var best: List<Blob>? = null
        var bestScore = Double.NEGATIVE_INFINITY
        for (i in sorted.indices) {
            val chain = arrayListOf(sorted[i])
            var href = sorted[i].h.toDouble()
            for (j in i + 1 until sorted.size) {
                val c = sorted[j]
                val last = chain.last()
                val dx = c.cx - last.cx
                // Up to ~3 pitches: tolerates one or two characters hidden by glare, dirt or snow.
                if (dx > MAX_GAP * href) break
                if (dx < 0.25 * href) continue
                val hr = c.h / href
                if (hr < 0.75 || hr > 1.33) continue
                // With one member the slope is unknown: allow the rise of a row rolled by up to ~20 degrees.
                val tolerance = if (chain.size >= 2) 0.3 * href else 0.3 * href + 0.36 * dx
                val predY = if (chain.size >= 2) {
                    val (a, b) = fitLine(chain)
                    a + b * c.cx
                } else last.cy
                if (abs(c.cy - predY) > tolerance) continue
                chain += c
                href = median(chain.map { it.h.toDouble() })
            }
            if (chain.size < 2) continue
            val hs = chain.map { it.h.toDouble() }
            val m = hs.average()
            val cv = sqrt(hs.sumOf { (it - m) * (it - m) } / hs.size) / m
            val score = chain.size - cv
            if (score > bestScore) {
                bestScore = score
                best = chain
            }
        }
        val chars = best ?: return null
        val (intercept, slope) = fitLine(chars)
        val hs = chars.map { it.h.toDouble() }
        val m = hs.average()
        val cv = sqrt(hs.sumOf { (it - m) * (it - m) } / hs.size) / m
        val theta = atan(abs(slope))
        // A rolled character's bounding box is taller than the character: h_box = h cos(t) + w sin(t).
        val charHeight = median(hs) / (cos(theta) + UkPlate.CHAR_ASPECT * sin(theta))
        val pitches = chars.zipWithNext { a, b -> hypot(b.cx - a.cx, b.cy - a.cy) }
        val pitch = if (pitches.isEmpty()) 0.0 else median(pitches)
        val set = chars.toSet()
        return CharRow(chars, cands.filter { it !in set }, charHeight, cv, slope, intercept, pitch)
    }
}
