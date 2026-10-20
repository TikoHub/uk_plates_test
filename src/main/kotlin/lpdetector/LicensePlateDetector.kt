package lpdetector

import org.bytedeco.javacpp.PointerScope
import java.awt.image.BufferedImage

/**
 * UK number plate detector: answers whether an image contains a plate (no character recognition).
 *
 * ```
 * LicensePlateDetector(DetectorConfig.load()).use { detector ->
 *     val present = detector.containsLicensePlate(image)   // Boolean
 *     val result = detector.detect(image)                  // verdict, confidence, boxes, measured conditions
 * }
 * ```
 * Thread-safe; create one instance and share it (the ONNX session is expensive to create).
 */
class LicensePlateDetector(
    val config: DetectorConfig = DetectorConfig.load(),
    backend: PlateBackend? = null,
) : AutoCloseable {
    private val backend: PlateBackend = backend ?: createBackend(config)
    val backendKind: BackendKind get() = backend.kind
    val threshold: Double = config.thresholdFor(this.backend.kind)
    val limits: OperatingLimits = config.limitsFor(this.backend.kind)
    private val gate = QualityGate(limits)

    /**
     * True if the image contains a UK number plate.
     *
     * When the image is outside the operating conditions and no plate is found, behaviour follows
     * [DetectorConfig.unsuitablePolicy]: by default an [UnsuitableImageException] is thrown instead of guessing.
     */
    fun containsLicensePlate(image: BufferedImage): Boolean {
        val r = detect(image)
        return when (r.verdict) {
            Verdict.PLATE_PRESENT -> true
            Verdict.NO_PLATE -> false
            Verdict.IMAGE_UNSUITABLE -> when (config.unsuitablePolicy) {
                UnsuitablePolicy.THROW -> throw UnsuitableImageException(r)
                UnsuitablePolicy.RETURN_FALSE -> false
                UnsuitablePolicy.BEST_GUESS -> r.confidence >= threshold
            }
        }
    }

    /** Full result: verdict, best confidence (0..1), plate boxes and measured operating conditions. */
    fun detect(image: BufferedImage): DetectionResult {
        val t0 = System.nanoTime()
        PointerScope().use {
            val bgr = Cv.toMat(image)
            val scale = backend.inputScale(bgr.cols(), bgr.rows())
            val quality = gate.measureImage(bgr, scale)
            val minWidth = gate.guaranteedMinPlateWidth(scale)
            val hard = gate.hardIssues(quality)
            val soft = gate.softIssues(quality)

            fun result(verdict: Verdict, candidates: List<PlateDetection>, issues: List<Violation>) = DetectionResult(
                verdict = verdict,
                confidence = candidates.firstOrNull()?.confidence ?: 0.0,
                plates = candidates.filter { it.confidence >= threshold },
                candidates = candidates,
                quality = quality,
                issues = issues,
                imageIssues = hard + soft,
                guaranteedMinPlateWidthPx = minWidth,
                threshold = threshold,
                backend = backend.name,
                elapsedMs = (System.nanoTime() - t0) / 1_000_000,
            )

            if (config.qualityGate && hard.isNotEmpty()) return result(Verdict.IMAGE_UNSUITABLE, emptyList(), hard)

            val gray = Cv.gray(bgr)
            val candidates = backend.detect(bgr, config.candidateMinScore)
                .filter { it.box.aspect in config.minBoxAspect..config.maxBoxAspect }
                .map { d ->
                    val m = gate.measurePlate(bgr, gray, d.box, scale, d.corners)
                    val score = d.score.coerceIn(0.0, 1.0)
                    PlateDetection(d.box, verify(score, m), score, d.corners, m, gate.plateViolations(m, scale))
                }
                .sortedByDescending { it.confidence }

            if (candidates.any { it.confidence >= threshold }) return result(Verdict.PLATE_PRESENT, candidates, emptyList())
            if (!config.qualityGate) return result(Verdict.NO_PLATE, candidates, emptyList())

            if (soft.isNotEmpty()) return result(Verdict.IMAGE_UNSUITABLE, candidates, soft)
            // Something plate-like is there, but too small/blurred/occluded to be sure either way.
            val suspect = candidates.firstOrNull { it.confidence >= config.suspectMinScore && !it.withinOperatingConditions }
            if (suspect != null) return result(Verdict.IMAGE_UNSUITABLE, candidates, suspect.violations)
            return result(Verdict.NO_PLATE, candidates, emptyList())
        }
    }

    /**
     * Measures the operating conditions of a known plate region (e.g. an annotated box) without detection,
     * and lists the limits it violates. Useful to check whether a dataset lies inside the envelope.
     */
    fun measureRegion(image: BufferedImage, box: Box): Pair<PlateMetrics, List<Violation>> = PointerScope().use {
        val bgr = Cv.toMat(image)
        val scale = backend.inputScale(bgr.cols(), bgr.rows())
        val m = gate.measurePlate(bgr, Cv.gray(bgr), box, scale, null)
        m to gate.plateViolations(m, scale)
    }

    /**
     * Character verification for the ONNX backend: a YOLO plate detector also fires on blank plates, empty
     * plate holders and plate-shaped stickers. Scaling the score by the number of segmented characters keeps
     * real plates (7 characters) unchanged and pushes character-less boxes below the threshold.
     * The classical backend's score is already character-based.
     */
    private fun verify(score: Double, m: PlateMetrics): Double {
        if (!config.charVerification || backend.kind != BackendKind.ONNX) return score
        val evidence = minOf(m.visibleChars, 5) / 5.0
        return score * (0.45 + 0.55 * evidence)
    }

    override fun close() = backend.close()

    companion object {
        fun createBackend(config: DetectorConfig): PlateBackend = when (config.resolveBackend()) {
            BackendKind.ONNX -> OnnxYoloBackend(config.modelPath, config.outputFormat, config.modelInputSize, config.onnxThreads)
            BackendKind.CLASSICAL -> ClassicalBackend(config.classicalMaxSide, config.limitsFor(BackendKind.CLASSICAL).minCharHeightPx)
        }
    }
}
