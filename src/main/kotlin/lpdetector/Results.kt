package lpdetector

/** Final answer of [LicensePlateDetector.detect]. */
enum class Verdict {
    /** At least one plate scored at or above the decision threshold. */
    PLATE_PRESENT,

    /** No plate found and the image satisfies the operating conditions, so absence is a reliable answer. */
    NO_PLATE,

    /** No plate found, but the image (or a weak candidate in it) is outside the operating conditions. */
    IMAGE_UNSUITABLE,
}

/** An operating condition from OPERATING_CONDITIONS.md. */
enum class Condition(val title: String) {
    IMAGE_SIZE("image too small"),
    UNDEREXPOSED("image underexposed"),
    OVEREXPOSED("image overexposed"),
    BLUR_GLOBAL("image blurred"),
    NOISE("image too noisy"),
    PLATE_TOO_SMALL("plate narrower than the minimum width"),
    CHAR_TOO_SMALL("characters shorter than the minimum height"),
    PLATE_FRACTION_HIGH("plate fills too much of the frame"),
    LOW_CONTRAST("plate contrast too low"),
    PLATE_DARK("plate background too dark"),
    BLUR_PLATE("plate blurred"),
    GLARE("glare on the plate"),
    OCCLUSION("too few characters visible"),
    ROLL("roll angle too large"),
    YAW("yaw angle too large"),
    PITCH("pitch angle too large"),
}

/** A measured value outside its limit. */
data class Violation(val condition: Condition, val measured: Double, val limit: Double) {
    override fun toString(): String = "${condition.name}: ${condition.title} (measured %.3f, limit %.3f)".format(measured, limit)
}

/**
 * Measured conditions of one plate candidate. Pixel values refer to the source image.
 * Angles are estimated from the character row and are approximate (about ±10°).
 */
data class PlateMetrics(
    /** Width of the axis-aligned plate box, px. */
    val widthPx: Double,
    val heightPx: Double,
    /** Plate width as seen by the detector after it rescales the image, px. */
    val detectorWidthPx: Double,
    /** Plate box width / image width. */
    val frameFraction: Double,
    /** Median character height, px (estimated from the box when characters cannot be segmented). */
    val charHeightPx: Double,
    /** Characters segmented in a single aligned row (7 on a fully visible current-format plate). */
    val visibleChars: Int,
    /** 90th percentile of luminance inside the box (plate background). */
    val backgroundLuma: Double,
    /** 10th percentile of luminance inside the box (characters). */
    val inkLuma: Double,
    /** (P90 - P10) / (P90 + P10). */
    val michelsonContrast: Double,
    /** P90 - P10, grey levels. */
    val lumaDelta: Double,
    /**
     * Blur as a fraction of the character stroke width: edge-blur sigma measured on the plate box resized to
     * 128 px wide, divided by the stroke there (14/520 x 128 = 3.45 px). Null when no strong edges are found.
     */
    val blurToStroke: Double?,
    /** The same blur sigma in source-image pixels. */
    val blurSigmaPx: Double?,
    /** Variance of the Laplacian on the 128 px crop (reference only: depends on contrast and noise). */
    val laplacianVariance: Double,
    /** Share of box pixels with luminance >= 250. */
    val glareFraction: Double,
    val rollDeg: Double?,
    val yawDeg: Double?,
    val pitchDeg: Double?,
)

/** One plate candidate. */
data class PlateDetection(
    /** Axis-aligned box in source-image pixels. */
    val box: Box,
    /** Final confidence, 0..1 (backend score, combined with character evidence when enabled). */
    val confidence: Double,
    /** Raw backend score before character verification. */
    val backendScore: Double,
    /** Plate corners (clockwise from top-left) when the backend estimates them, else null. */
    val corners: List<Pt>?,
    val metrics: PlateMetrics,
    /** Operating conditions this plate violates; empty means the detection is inside the guaranteed envelope. */
    val violations: List<Violation>,
) {
    val withinOperatingConditions: Boolean get() = violations.isEmpty()
}

/** Global image measurements taken before detection. */
data class ImageQualityReport(
    val width: Int,
    val height: Int,
    /** Mean BT.601 luminance, 0..255. */
    val meanLuma: Double,
    val p01Luma: Int,
    val p99Luma: Int,
    /** Share of pixels with luminance >= 250. */
    val saturatedFraction: Double,
    /** Share of pixels with luminance <= 10. */
    val darkFraction: Double,
    /**
     * Edge-blur sigma of the sharpest quarter of strong edges, in source px (measured on the image resized to
     * <= 640 px). Null when the image has no strong edges, i.e. could not hold a plate with enough contrast.
     */
    val blurSigmaPx: Double?,
    /** Largest blur sigma (source px) at which a minimum-width plate is still inside the envelope. */
    val maxBlurSigmaPx: Double,
    /** Sensor-noise sigma, grey levels (Immerkaer estimate on the image resized to <= 640 px). */
    val noiseSigma: Double,
    val grayscale: Boolean,
)

/** Full answer: verdict, confidence and coordinates. */
data class DetectionResult(
    val verdict: Verdict,
    /** Confidence of the best candidate (0 when there is none). */
    val confidence: Double,
    /** Plates at or above the threshold, best first. */
    val plates: List<PlateDetection>,
    /** All candidates at or above `candidateMinScore`, including those below the threshold, best first. */
    val candidates: List<PlateDetection>,
    val quality: ImageQualityReport,
    /** Why the verdict is IMAGE_UNSUITABLE; empty otherwise. */
    val issues: List<Violation>,
    /** Global image conditions outside the limits (exposure, blur, noise), whatever the verdict. */
    val imageIssues: List<Violation>,
    /**
     * A plate narrower than this (px, in this image) may be missed. Depends on image size because the
     * detector rescales the image to its input resolution.
     */
    val guaranteedMinPlateWidthPx: Double,
    val threshold: Double,
    val backend: String,
    val elapsedMs: Long,
) {
    val best: PlateDetection? get() = candidates.firstOrNull()
}

/** Thrown by [LicensePlateDetector.containsLicensePlate] under [UnsuitablePolicy.THROW]. */
class UnsuitableImageException(val result: DetectionResult) :
    RuntimeException("Image is outside the operating conditions: " + result.issues.joinToString("; "))
