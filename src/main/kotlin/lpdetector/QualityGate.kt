package lpdetector

import org.bytedeco.opencv.opencv_core.Mat
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/** Measures global image quality and per-plate conditions, and checks them against [OperatingLimits]. */
internal class QualityGate(private val limits: OperatingLimits) {

    /** @param detectorScale [PlateBackend.inputScale] for this image (sets the minimum plate width). */
    fun measureImage(bgr: Mat, detectorScale: Double): ImageQualityReport {
        val s = analysisScale(bgr.cols(), bgr.rows())
        val small = Cv.scale(bgr, s)
        val gray = Cv.gray(small)
        val hist = Cv.histogram(gray)
        // The sharpest quarter of strong edges: the subject may be in focus while the background is not.
        val sigma = Cv.edgeBlurSigma(gray, 0.25)?.let { it / s }
        return ImageQualityReport(
            width = bgr.cols(),
            height = bgr.rows(),
            meanLuma = Cv.mean(hist),
            p01Luma = Cv.percentile(hist, 0.01),
            p99Luma = Cv.percentile(hist, 0.99),
            saturatedFraction = Cv.fractionAtLeast(hist, 250),
            darkFraction = Cv.fractionAtMost(hist, 10),
            blurSigmaPx = sigma,
            maxBlurSigmaPx = maxGlobalBlur(detectorScale),
            noiseSigma = Cv.noiseSigma(gray),
            grayscale = Cv.isGrayscale(small),
        )
    }

    private fun analysisScale(w: Int, h: Int) = min(1.0, ANALYSIS_SIDE.toDouble() / max(w, h))

    /** Global blur limit (source px), as a multiple of the stroke of a minimum-width plate. */
    private fun maxGlobalBlur(detectorScale: Double): Double =
        limits.maxGlobalBlurToStroke * UkPlate.STROKE_TO_PLATE_WIDTH * guaranteedMinPlateWidth(detectorScale)

    /** Problems that make detection pointless: the verdict is IMAGE_UNSUITABLE without running the detector. */
    fun hardIssues(q: ImageQualityReport): List<Violation> {
        val out = ArrayList<Violation>()
        val side = min(q.width, q.height).toDouble()
        if (side < limits.minImageSide) out += Violation(Condition.IMAGE_SIZE, side, limits.minImageSide.toDouble())
        // An image narrower than the minimum plate (with the required margin) cannot hold a detectable plate.
        val minWidth = limits.minPlateWidthPx / limits.maxFrameFraction
        if (q.width < minWidth) out += Violation(Condition.IMAGE_SIZE, q.width.toDouble(), minWidth)
        return out
    }

    /**
     * Problems that make a negative answer unreliable. A confident positive is still reported (a plate the
     * detector is sure about is there even in a dark or soft image), but "no plate" becomes IMAGE_UNSUITABLE.
     */
    fun softIssues(q: ImageQualityReport): List<Violation> {
        val out = ArrayList<Violation>()
        if (q.meanLuma < limits.minMeanLuma) out += Violation(Condition.UNDEREXPOSED, q.meanLuma, limits.minMeanLuma)
        if (q.meanLuma > limits.maxMeanLuma) out += Violation(Condition.OVEREXPOSED, q.meanLuma, limits.maxMeanLuma)
        if (q.saturatedFraction > limits.maxSaturatedFraction) out += Violation(Condition.OVEREXPOSED, q.saturatedFraction, limits.maxSaturatedFraction)
        // No strong edges at all (blurSigmaPx == null) means no plate with the required contrast can be there.
        val sigma = q.blurSigmaPx
        if (sigma != null && sigma > q.maxBlurSigmaPx) out += Violation(Condition.BLUR_GLOBAL, sigma, q.maxBlurSigmaPx)
        if (q.noiseSigma > limits.maxNoiseSigma) out += Violation(Condition.NOISE, q.noiseSigma, limits.maxNoiseSigma)
        return out
    }

    /** Smallest plate width (source px) inside the envelope for an image of this size. */
    fun guaranteedMinPlateWidth(detectorScale: Double): Double =
        max(limits.minPlateWidthPx, limits.minPlateDetectorWidthPx / detectorScale)

    fun measurePlate(bgr: Mat, gray: Mat, box: Box, detectorScale: Double, corners: List<Pt>?): PlateMetrics {
        val w = gray.cols()
        val h = gray.rows()
        val b = box.clippedTo(w, h)
        val rect = Cv.rect(b, w, h)
        val rowRect = Cv.rect(b.expanded(0.08, 0.25), w, h)
        val row = rowRect?.let { CharRowAnalyzer.analyze(Cv.roi(gray, it), minChars = 2) }
        val charHeight = row?.charHeight ?: (UkPlate.CHAR_TO_PLATE_HEIGHT * min(b.height, b.width / UkPlate.ASPECT))
        var bg = 0.0
        var ink = 0.0
        var glare = 0.0
        var blurSigma: Double? = null
        var lapVar = 0.0
        if (rect != null) {
            val crop = Cv.roi(gray, rect)
            val hist = Cv.histogram(crop)
            bg = Cv.percentile(hist, 0.90).toDouble()
            ink = Cv.percentile(hist, 0.10).toDouble()
            glare = Cv.fractionAtLeast(hist, 250)
            // Large plates are downsized so characters are at most BLUR_CHAR_HEIGHT px tall: the measuring
            // window then spans the blurred edge, and the result is converted back to source pixels.
            val f = min(1.0, BLUR_CHAR_HEIGHT / charHeight)
            val norm = if (f < 1) Cv.scale(crop, f) else crop
            blurSigma = Cv.edgeBlurSigma(norm, 0.5, window = 11, minEdges = 10)?.let { it / f }
            lapVar = Cv.laplacianVariance(norm)
        }
        // Blur relative to the stroke, which is 14/79 of the measured character height (robust to roll/perspective).
        val stroke = UkPlate.STROKE_MM / UkPlate.CHAR_HEIGHT_MM * charHeight
        return PlateMetrics(
            widthPx = b.width,
            heightPx = b.height,
            detectorWidthPx = b.width * detectorScale,
            frameFraction = b.width / w,
            charHeightPx = charHeight,
            visibleChars = row?.count ?: 0,
            backgroundLuma = bg,
            inkLuma = ink,
            michelsonContrast = if (bg + ink > 0) (bg - ink) / (bg + ink) else 0.0,
            lumaDelta = bg - ink,
            blurToStroke = blurSigma?.let { it / stroke },
            blurSigmaPx = blurSigma,
            laplacianVariance = lapVar,
            glareFraction = glare,
            rollDeg = row?.rollDeg ?: corners?.let { rollFromCorners(it) },
            yawDeg = row?.yawDeg,
            pitchDeg = row?.pitchDeg,
        )
    }

    fun plateViolations(m: PlateMetrics, detectorScale: Double): List<Violation> {
        val out = ArrayList<Violation>()
        val minWidth = guaranteedMinPlateWidth(detectorScale)
        if (m.widthPx < minWidth) out += Violation(Condition.PLATE_TOO_SMALL, m.widthPx, minWidth)
        // Characters scale with the detector input like the plate does.
        val minChar = max(limits.minCharHeightPx, limits.minCharHeightPx * limits.minPlateDetectorWidthPx / limits.minPlateWidthPx / detectorScale)
        if (m.charHeightPx < minChar) out += Violation(Condition.CHAR_TOO_SMALL, m.charHeightPx, minChar)
        if (m.frameFraction > limits.maxFrameFraction) out += Violation(Condition.PLATE_FRACTION_HIGH, m.frameFraction, limits.maxFrameFraction)
        if (m.michelsonContrast < limits.minMichelsonContrast) out += Violation(Condition.LOW_CONTRAST, m.michelsonContrast, limits.minMichelsonContrast)
        if (m.lumaDelta < limits.minLumaDelta) out += Violation(Condition.LOW_CONTRAST, m.lumaDelta, limits.minLumaDelta)
        if (m.backgroundLuma < limits.minPlateBackgroundLuma) out += Violation(Condition.PLATE_DARK, m.backgroundLuma, limits.minPlateBackgroundLuma)
        // No measurable edge on a candidate means it is blurred beyond recognition (or not a plate).
        val blur = m.blurToStroke ?: Double.POSITIVE_INFINITY
        if (blur > limits.maxBlurToStroke) out += Violation(Condition.BLUR_PLATE, blur, limits.maxBlurToStroke)
        if (m.glareFraction > limits.maxGlareFraction) out += Violation(Condition.GLARE, m.glareFraction, limits.maxGlareFraction)
        if (m.visibleChars < limits.minVisibleChars) out += Violation(Condition.OCCLUSION, m.visibleChars.toDouble(), limits.minVisibleChars.toDouble())
        m.rollDeg?.let { if (abs(it) > limits.maxRollDeg) out += Violation(Condition.ROLL, abs(it), limits.maxRollDeg) }
        m.yawDeg?.let { if (it > limits.maxYawDeg) out += Violation(Condition.YAW, it, limits.maxYawDeg) }
        m.pitchDeg?.let { if (it > limits.maxPitchDeg) out += Violation(Condition.PITCH, it, limits.maxPitchDeg) }
        return out
    }

    private fun rollFromCorners(c: List<Pt>): Double =
        Math.toDegrees(kotlin.math.atan2(c[1].y - c[0].y, c[1].x - c[0].x))

    companion object {
        /** Global metrics are computed on the image resized to this longer side. */
        const val ANALYSIS_SIDE = 640

        /** Plates with taller characters are downsized to this character height before measuring blur. */
        const val BLUR_CHAR_HEIGHT = 20.0
    }
}
