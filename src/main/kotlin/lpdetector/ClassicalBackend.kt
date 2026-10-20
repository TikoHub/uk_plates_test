package lpdetector

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.javacpp.indexer.FloatIndexer
import org.bytedeco.opencv.opencv_core.Mat
import org.bytedeco.opencv.opencv_core.MatVector
import org.bytedeco.opencv.opencv_core.Size
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import org.bytedeco.opencv.global.opencv_imgproc as imgproc

/**
 * Model-free fallback detector (OpenCV).
 *
 * 1. Candidate regions: Canny edges -> morphological closing merges characters into a blob -> external
 *    contours -> filter by minAreaRect aspect (plate-like, near-horizontal). Runs on a 3-level pyramid so
 *    that plates of different sizes get merged at some level.
 * 2. Verification: inside each candidate, segment dark characters and look for a row of 4-9 aligned
 *    characters of similar height with UK pitch, on a bright white/yellow background, not surrounded by
 *    other text lines.
 *
 * Lower recall/precision than the ONNX model, especially on cluttered scenes with signage.
 */
class ClassicalBackend(
    private val maxSide: Int = 1280,
    /**
     * Rows with shorter characters (px, after downsizing to [maxSide]) are not reported: below this size the
     * UK layout cannot be verified and small scene text is indistinguishable from a distant plate.
     */
    private val minCharHeight: Double = 10.0,
) : PlateBackend {
    override val kind = BackendKind.CLASSICAL
    override val name = "classical-opencv"

    override fun inputScale(width: Int, height: Int): Double = min(1.0, maxSide.toDouble() / max(width, height))

    override fun detect(bgr: Mat, minScore: Double): List<RawDetection> = PointerScope().use {
        val s = inputScale(bgr.cols(), bgr.rows())
        val work = Cv.scale(bgr, s)
        val gray = Cv.gray(work)
        val color = !Cv.isGrayscale(work)
        val dets = ArrayList<RawDetection>()
        for (region in proposeRegions(gray)) {
            val roi = Cv.rect(region.expanded(0.08, 0.35), gray.cols(), gray.rows()) ?: continue
            val row = CharRowAnalyzer.analyze(Cv.roi(gray, roi), minChars = 4) ?: continue
            val corners = row.plateCorners().map { Pt(it.x + roi.x(), it.y + roi.y()) }
            var score = PlateScorer.score(row, Pt(roi.x().toDouble(), roi.y().toDouble()), corners, gray, work, color)
            // Too small to verify: report as a weak candidate only, so a possible distant plate makes the
            // image IMAGE_UNSUITABLE (via its PLATE_TOO_SMALL violation) instead of a silent "no plate".
            if (row.charHeight < minCharHeight) score = min(score, UNDERSIZED_MAX_SCORE)
            if (score < minScore) continue
            dets += RawDetection(Box.bounding(corners).clippedTo(gray.cols(), gray.rows()).scaled(1 / s), score, corners.map { Pt(it.x / s, it.y / s) })
        }
        nonMaxSuppression(dets, 0.3, { it.box }, { it.score })
    }

    private companion object {
        const val UNDERSIZED_MAX_SCORE = 0.4
    }

    private fun proposeRegions(gray: Mat): List<Box> {
        val out = ArrayList<Box>()
        var level = 1.0
        var g = gray
        while (min(g.cols(), g.rows()) >= 48 && level >= 0.25) {
            for (b in edgeBlobs(g)) out += b.scaled(1 / level)
            level /= 2
            g = Cv.scale(gray, level)
        }
        // Drop near-duplicates found at several levels.
        val unique = ArrayList<Box>()
        for (b in out.sortedByDescending { it.area }) if (unique.none { it.iou(b) > 0.7 }) unique += b
        return unique
    }

    private fun edgeBlobs(g: Mat): List<Box> {
        val blurred = Mat()
        imgproc.GaussianBlur(g, blurred, Size(3, 3), 0.0)
        val edges = Mat()
        imgproc.Canny(blurred, edges, 30.0, 90.0)
        val closed = Mat()
        imgproc.morphologyEx(edges, closed, imgproc.MORPH_CLOSE, imgproc.getStructuringElement(imgproc.MORPH_RECT, Size(17, 5)))
        val opened = Mat()
        imgproc.morphologyEx(closed, opened, imgproc.MORPH_OPEN, imgproc.getStructuringElement(imgproc.MORPH_RECT, Size(5, 5)))
        val contours = MatVector()
        imgproc.findContours(opened, contours, Mat(), imgproc.RETR_EXTERNAL, imgproc.CHAIN_APPROX_SIMPLE)
        val out = ArrayList<Box>()
        for (i in 0 until contours.size()) {
            val c = contours.get(i)
            val br = imgproc.boundingRect(c)
            if (br.height() < 6 || br.width() < 24 || br.width() > 0.95 * g.cols()) continue
            val rr = imgproc.minAreaRect(c)
            val pts = Mat()
            imgproc.boxPoints(rr, pts)
            val idx = pts.createIndexer<FloatIndexer>()
            val p = (0 until 4).map { Pt(idx.get(it.toLong(), 0L).toDouble(), idx.get(it.toLong(), 1L).toDouble()) }
            idx.release()
            val e1 = hypot(p[1].x - p[0].x, p[1].y - p[0].y)
            val e2 = hypot(p[2].x - p[1].x, p[2].y - p[1].y)
            val (long, short) = if (e1 >= e2) e1 to e2 else e2 to e1
            if (short < 5 || long / short !in 1.8..12.0) continue
            val (a, b) = if (e1 >= e2) p[0] to p[1] else p[1] to p[2]
            var angle = Math.toDegrees(atan2(b.y - a.y, b.x - a.x))
            if (angle > 90) angle -= 180
            if (angle < -90) angle += 180
            if (abs(angle) > 35) continue
            if (imgproc.contourArea(c) / (long * short) < 0.35) continue
            out += Box(br.x().toDouble(), br.y().toDouble(), br.width().toDouble(), br.height().toDouble())
        }
        return out
    }
}

/** Confidence of the classical backend: how much a character row looks like a UK plate (0..1). */
internal object PlateScorer {
    /**
     * @param offset position of the crop [row] was found in, within [gray]
     * @param corners plate corners in [gray] coordinates
     */
    fun score(row: CharRow, offset: Pt, corners: List<Pt>, gray: Mat, bgr: Mat, color: Boolean): Double {
        val sCount = when (row.count) {
            7 -> 1.0
            6 -> 0.92
            5 -> 0.8
            8 -> 0.7
            4 -> 0.55
            9 -> 0.35
            else -> 0.0
        }
        if (sCount == 0.0) return 0.0
        val sHeight = (1 - row.heightCv / 0.25).coerceIn(0.0, 1.0)
        val pr = row.pitch / row.charHeight
        val sPitch = exp(-((pr - UkPlate.PITCH_TO_CHAR_HEIGHT) / 0.3).let { it * it })

        // UK characters are monospaced (61 mm pitch) apart from one wider group gap; proportional sign text is not.
        val gaps = row.chars.zipWithNext { a, b -> b.cx - a.cx }
        val regular = if (gaps.size >= 4) gaps.sorted().dropLast(1) else gaps
        val gapMean = regular.average()
        val gapCv = kotlin.math.sqrt(regular.sumOf { (it - gapMean) * (it - gapMean) } / regular.size) / gapMean
        val sRegularity = (1 - gapCv / 0.2).coerceIn(0.0, 1.0)
        val sLayout = if (row.count == 7) {
            val widest = gaps.indices.maxBy { gaps[it] }
            if (widest == 3 && gaps[widest] / gapMean in 1.15..1.8) 1.0 else 0.6
        } else 0.8

        val rect = Cv.rect(Box.bounding(corners), gray.cols(), gray.rows()) ?: return 0.0
        val g = Cv.roi(gray, rect)
        val hist = Cv.histogram(g)
        val p10 = Cv.percentile(hist, 0.10)
        val p90 = Cv.percentile(hist, 0.90)
        val delta = (p90 - p10).toDouble()
        val sContrast = ((delta - 25) / 60).coerceIn(0.0, 1.0)
        // A plate is mostly background: the bright class should dominate the box.
        val mid = (p10 + p90) / 2
        val brightFrac = Cv.fractionAtLeast(hist, mid + 1)
        val sBackground = ((brightFrac - 0.35) / 0.25).coerceIn(0.0, 1.0)
        val background = if (color) meanHsv(Cv.roi(bgr, rect), g) { it > mid } else null
        val sColor = background?.let { colorScore(it) } ?: 0.85
        // UK characters are black: coloured text (signs, stickers) is not a plate.
        val sInk = if (color) inkScore(row, offset, bgr, gray, mid, background) else 1.0
        val michelson = (p90 - p10).toDouble() / (p90 + p10 + 1e-6)
        val sMichelson = (michelson / 0.25).coerceIn(0.0, 1.0)

        val sIsolation = 1.0 / (1.0 + 0.5 * textNeighbours(row, offset, gray))

        val quality = listOf(sHeight, sPitch, sRegularity, sLayout, sContrast, sBackground, sColor).average()
        return (sCount * (0.3 + 0.7 * quality) * sIsolation * sInk * sMichelson).coerceIn(0.0, 1.0)
    }

    /**
     * 1 when the character pixels (dark pixels inside the character boxes) are black. Blur, dirt and low
     * contrast blend black ink with the background: grey on a white plate, dark yellow on a yellow one, so
     * those count as black too; saturated ink of another hue (blue sign text) does not.
     */
    private fun inkScore(row: CharRow, offset: Pt, bgr: Mat, gray: Mat, threshold: Int, background: Triple<Double, Double, Double>?): Double {
        val rects = row.chars.mapNotNull { ch ->
            Cv.rect(Box(ch.x + offset.x, ch.y + offset.y, ch.w.toDouble(), ch.h.toDouble()), gray.cols(), gray.rows())
        }
        val (hue, sat, value) = meanHsv(rects.map { Cv.roi(bgr, it) }, rects.map { Cv.roi(gray, it) }) { it <= threshold } ?: return 0.0
        if (sat < 0.45 || value < 0.35) return 1.0
        val yellowPlate = background != null && isYellow(background)
        return if (yellowPlate && hue in 25.0..80.0) 1.0 else 0.4
    }

    private fun isYellow(hsv: Triple<Double, Double, Double>) = hsv.first in 35.0..70.0 && hsv.second >= 0.3 && hsv.third > 0.35

    private fun meanHsv(bgr: Mat, gray: Mat, select: (Int) -> Boolean) = meanHsv(listOf(bgr), listOf(gray), select)

    /** Mean colour (as HSV) of the pixels whose grey level satisfies [select]; null if there are none. */
    private fun meanHsv(bgrs: List<Mat>, grays: List<Mat>, select: (Int) -> Boolean): Triple<Double, Double, Double>? {
        var sb = 0.0
        var sg = 0.0
        var sr = 0.0
        var n = 0
        for ((bgr, gray) in bgrs.zip(grays)) {
            val c = Cv.bytes(bgr)
            val g = Cv.bytes(gray)
            for (i in g.indices) {
                if (!select(g[i].toInt() and 0xFF)) continue
                sb += c[i * 3].toInt() and 0xFF
                sg += c[i * 3 + 1].toInt() and 0xFF
                sr += c[i * 3 + 2].toInt() and 0xFF
                n++
            }
        }
        return if (n == 0) null else rgbToHsv(sr / n, sg / n, sb / n)
    }

    /**
     * Character-like blobs of similar size in other text lines above/below the row, or continuing the row
     * beyond where the plate would end. Plates are isolated; signs and documents are not.
     */
    private fun textNeighbours(row: CharRow, offset: Pt, gray: Mat): Int {
        val h = row.charHeight
        val x0 = row.chars.first().x + offset.x
        val x1 = row.chars.last().let { it.x + it.w } + offset.x
        val yLine = { x: Double -> row.intercept + offset.y + row.slope * (x - offset.x) }
        val ctxBox = Box.ofCorners(x0 - 2 * h, minOf(yLine(x0), yLine(x1)) - 3 * h, x1 + 2 * h, maxOf(yLine(x0), yLine(x1)) + 3 * h)
        val ctx = Cv.rect(ctxBox, gray.cols(), gray.rows()) ?: return 0
        val rowSet = row.chars.map { Pt(it.cx + offset.x, it.cy + offset.y) }
        return CharRowAnalyzer.charLikeBlobs(Cv.roi(gray, ctx)).count { b ->
            val cx = b.cx + ctx.x()
            val cy = b.cy + ctx.y()
            if (b.h < 0.6 * h || b.h > 1.5 * h) return@count false
            if (rowSet.any { abs(it.x - cx) < 0.2 * h && abs(it.y - cy) < 0.2 * h }) return@count false
            val d = abs(cy - yLine(cx))
            val otherLine = cx in x0..x1 && d in 0.9 * h..2.6 * h
            val continuation = d < 0.4 * h && (cx in x0 - 1.6 * h..x0 - 0.3 * h || cx in x1 + 0.3 * h..x1 + 1.6 * h)
            otherLine || continuation
        }
    }

    /** 1 for a white or yellow background, lower for other colours. */
    private fun colorScore(background: Triple<Double, Double, Double>): Double {
        val (_, sat, value) = background
        val white = sat < 0.22 && value > 0.35
        return if (white || isYellow(background)) 1.0 else 0.3
    }

    private fun rgbToHsv(r: Double, g: Double, b: Double): Triple<Double, Double, Double> {
        val mx = maxOf(r, g, b)
        val mn = minOf(r, g, b)
        val d = mx - mn
        val hue = when {
            d < 1e-9 -> 0.0
            mx == r -> 60 * (((g - b) / d) % 6)
            mx == g -> 60 * ((b - r) / d + 2)
            else -> 60 * ((r - g) / d + 4)
        }.let { if (it < 0) it + 360 else it }
        val sat = if (mx <= 0) 0.0 else d / mx
        return Triple(hue, sat, mx / 255.0)
    }
}
