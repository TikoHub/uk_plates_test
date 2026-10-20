package lpdetector.tools

import lpdetector.Box
import lpdetector.DetectionResult
import lpdetector.DetectorConfig
import lpdetector.LicensePlateDetector
import lpdetector.Verdict
import java.nio.file.Files
import java.nio.file.Path
import java.util.Locale
import kotlin.system.exitProcess

/**
 * Outcome for one image. [insidePlates]: labelled plates inside the operating conditions, measured on the plate
 * region of the undegraded image plus the image checks (the classification `sweep` uses for its joint validation).
 */
data class EvalRecord(val image: LabeledImage, val result: DetectionResult, val insidePlates: List<Box> = emptyList()) {
    /** For positives with box labels: a plate at/above the threshold overlaps a labelled plate. */
    val localized: Boolean get() = image.plates.isNullOrEmpty() || result.plates.any { p -> image.plates.any { p.box.matches(it) } }

    /** A plate at/above the threshold overlaps a labelled plate that is inside the operating conditions. */
    val foundInside: Boolean get() = result.verdict == Verdict.PLATE_PRESENT && result.plates.any { p -> insidePlates.any { p.box.matches(it) } }

    /** Best confidence of a candidate that matches a labelled plate (any candidate if there are no box labels). */
    fun matchedConfidence(): Double {
        val gt = image.plates
        if (!image.positive || gt.isNullOrEmpty()) return result.confidence
        return result.candidates.filter { c -> gt.any { c.box.matches(it) } }.maxOfOrNull { it.confidence } ?: 0.0
    }

    /** Best confidence of a candidate that matches a labelled plate inside the operating conditions. */
    fun insideConfidence(): Double =
        result.candidates.filter { c -> insidePlates.any { c.box.matches(it) } }.maxOfOrNull { it.confidence } ?: 0.0
}

/** Confusion counts. IMAGE_UNSUITABLE answers are counted separately and excluded from P/R. */
data class Metrics(val tp: Int, val fp: Int, val tn: Int, val fn: Int, val unsuitablePos: Int, val unsuitableNeg: Int) {
    val decided: Int get() = tp + fp + tn + fn
    val total: Int get() = decided + unsuitablePos + unsuitableNeg
    val precision: Double get() = if (tp + fp == 0) 1.0 else tp.toDouble() / (tp + fp)
    val recall: Double get() = if (tp + fn == 0) 1.0 else tp.toDouble() / (tp + fn)
    val f1: Double get() = if (precision + recall == 0.0) 0.0 else 2 * precision * recall / (precision + recall)
    val falsePositiveRate: Double get() = if (fp + tn == 0) 0.0 else fp.toDouble() / (fp + tn)
    /** (FP + FN) / decided answers. */
    val errorRate: Double get() = if (decided == 0) 0.0 else (fp + fn).toDouble() / decided
    /** Share of images answered IMAGE_UNSUITABLE. */
    val unsuitableRate: Double get() = if (total == 0) 0.0 else (unsuitablePos + unsuitableNeg).toDouble() / total
    /** Recall if IMAGE_UNSUITABLE on a positive counts as a miss. */
    val strictRecall: Double get() = if (tp + fn + unsuitablePos == 0) 1.0 else tp.toDouble() / (tp + fn + unsuitablePos)

    companion object {
        /** Image-level metrics of the actual verdicts (what containsLicensePlate returns). */
        fun ofVerdicts(records: List<EvalRecord>): Metrics {
            var tp = 0; var fp = 0; var tn = 0; var fn = 0; var up = 0; var un = 0
            for (r in records) {
                when (r.result.verdict) {
                    Verdict.IMAGE_UNSUITABLE -> if (r.image.positive) up++ else un++
                    Verdict.PLATE_PRESENT -> if (r.image.positive) tp++ else fp++
                    Verdict.NO_PLATE -> if (r.image.positive) fn++ else tn++
                }
            }
            return Metrics(tp, fp, tn, fn, up, un)
        }

        /** Detector-only metrics at [threshold], ignoring the quality gate (for threshold tuning). */
        fun atThreshold(records: List<EvalRecord>, threshold: Double): Metrics {
            var tp = 0; var fp = 0; var tn = 0; var fn = 0
            for (r in records) {
                if (r.image.positive) {
                    if (r.matchedConfidence() >= threshold) tp++ else fn++
                    // A confident box elsewhere on a positive image is still a false alarm.
                    if (r.image.plates?.isNotEmpty() == true &&
                        r.result.candidates.any { c -> c.confidence >= threshold && r.image.plates.none { c.box.matches(it) } }
                    ) fp++
                } else {
                    if (r.result.confidence >= threshold) fp++ else tn++
                }
            }
            return Metrics(tp, fp, tn, fn, 0, 0)
        }
    }
}

fun evaluate(detector: LicensePlateDetector, images: List<LabeledImage>, progress: Boolean = false): List<EvalRecord> =
    images.mapIndexed { i, img ->
        if (progress && i % 50 == 0) System.err.println("  ${i}/${images.size}")
        val image = Dataset.readImage(img.path)
        val result = detector.detect(image)
        val inside = if (!img.positive || result.imageIssues.isNotEmpty()) emptyList()
            else img.plates.orEmpty().filter { detector.measureRegion(image, it).second.isEmpty() }
        EvalRecord(img, result, inside)
    }

fun formatMetrics(m: Metrics): String = String.format(
    Locale.ROOT,
    "TP=%d FP=%d TN=%d FN=%d unsuitable(pos)=%d unsuitable(neg)=%d | precision=%.4f recall=%.4f F1=%.4f FPR=%.4f error=%.4f unsuitable=%.4f strictRecall=%.4f",
    m.tp, m.fp, m.tn, m.fn, m.unsuitablePos, m.unsuitableNeg, m.precision, m.recall, m.f1, m.falsePositiveRate, m.errorRate, m.unsuitableRate, m.strictRecall,
)

/**
 * Evaluates the detector on a labelled folder and prints precision, recall, error rate and a threshold sweep.
 *
 *   gradlew evaluate --args="--dir data/test [--config lpd.properties] [--out build/reports/eval]
 *                            [--min-precision 0.95] [--min-recall 0.90]"
 *
 * Exit code 1 when a --min-* requirement is not met (usable in CI).
 */
fun main(argv: Array<String>) {
    val args = Args(argv)
    val dir = args.path("dir") ?: error("--dir is required")
    val out = args.path("out") ?: Path.of("build", "reports", "eval")
    val config = DetectorConfig.load(args.path("config"))
    val images = Dataset.load(dir)
    require(images.isNotEmpty()) { "No images found in $dir" }

    val records = LicensePlateDetector(config).use { detector ->
        println("Evaluating ${images.size} images (${images.count { it.positive }} positive) with ${detector.backendKind}, threshold ${detector.threshold}")
        evaluate(detector, images, progress = true)
    }
    val report = report(records)
    println(report)

    Files.createDirectories(out)
    Files.writeString(out.resolve("summary.txt"), report)
    Files.write(out.resolve("per_image.csv"), listOf("image,label,verdict,confidence,localized,box,issues,ms,inside") + records.map { r ->
        listOf(
            r.image.path.toString(), if (r.image.positive) "positive" else "negative", r.result.verdict.name,
            String.format(Locale.ROOT, "%.4f", r.result.confidence), r.localized.toString(),
            r.result.best?.box?.toString().orEmpty(), r.result.issues.joinToString(" | ") { it.condition.name }, r.result.elapsedMs.toString(),
            r.insidePlates.isNotEmpty().toString(),
        ).joinToString(",") { "\"" + it.replace("\"", "'") + "\"" }
    })
    println("Reports written to ${out.toAbsolutePath()}")

    val verdicts = Metrics.ofVerdicts(records)
    val minP = args.double("min-precision")
    val minR = args.double("min-recall")
    if ((minP != null && verdicts.precision < minP) || (minR != null && verdicts.recall < minR)) {
        System.err.println("FAILED: precision/recall below the required minimum")
        exitProcess(1)
    }
}

fun report(records: List<EvalRecord>): String = buildString {
    val v = Metrics.ofVerdicts(records)
    appendLine("== Verdicts (quality gate on; IMAGE_UNSUITABLE excluded from P/R) ==")
    appendLine(formatMetrics(v))
    val byIssue = records.filter { it.result.verdict == Verdict.IMAGE_UNSUITABLE }
        .flatMap { r -> r.result.issues.map { it.condition }.distinct() }.groupingBy { it }.eachCount()
    if (byIssue.isNotEmpty()) appendLine("IMAGE_UNSUITABLE reasons: " + byIssue.entries.sortedByDescending { it.value }.joinToString { "${it.key}=${it.value}" })
    val boxed = records.filter { it.image.positive && !it.image.plates.isNullOrEmpty() && it.result.verdict == Verdict.PLATE_PRESENT }
    if (boxed.isNotEmpty()) appendLine("Localisation: ${boxed.count { it.localized }}/${boxed.size} true positives overlap the labelled plate")
    val inside = records.filter { it.insidePlates.isNotEmpty() }
    val negatives = records.filter { !it.image.positive }
    if (inside.isNotEmpty()) {
        fun share(p: (EvalRecord) -> Boolean) = inside.count(p) / inside.size.toDouble()
        appendLine(String.format(Locale.ROOT,
            "Inside the operating conditions (measured on the labelled plate): %d of %d positives; plate found %.4f, NO_PLATE (silent miss) %.4f, IMAGE_UNSUITABLE %.4f",
            inside.size, records.count { it.image.positive }, share { it.foundInside },
            share { it.result.verdict == Verdict.NO_PLATE }, share { it.result.verdict == Verdict.IMAGE_UNSUITABLE }))
    }
    val ms = records.map { it.result.elapsedMs }.sorted()
    appendLine(String.format(Locale.ROOT, "Latency ms: median=%d p95=%d max=%d", ms[ms.size / 2], ms[(ms.size * 0.95).toInt().coerceAtMost(ms.size - 1)], ms.last()))
    appendLine()
    appendLine("== Threshold sweep (detector only, no quality gate) ==")
    appendLine("recall(in): positives inside the operating conditions; FPR(neg): negative images with a box at/above the threshold")
    appendLine("threshold  precision  recall   F1      FPR     errors  recall(in)  FPR(neg)")
    var bestF1 = -1.0
    var bestT = 0.0
    var bestJ = -1.0
    var bestJT = 0.0
    for (i in 1..19) {
        val t = i * 0.05
        val m = Metrics.atThreshold(records, t)
        if (m.f1 > bestF1) { bestF1 = m.f1; bestT = t }
        val recallIn = if (inside.isEmpty()) Double.NaN else inside.count { it.insideConfidence() >= t } / inside.size.toDouble()
        val fprNeg = if (negatives.isEmpty()) Double.NaN else negatives.count { it.result.confidence >= t } / negatives.size.toDouble()
        if (recallIn - fprNeg > bestJ) { bestJ = recallIn - fprNeg; bestJT = t }
        appendLine(String.format(Locale.ROOT, "  %.2f     %.4f     %.4f   %.4f  %.4f  %-6d  %.4f      %.4f",
            t, m.precision, m.recall, m.f1, m.falsePositiveRate, m.fp + m.fn, recallIn, fprNeg))
    }
    appendLine(String.format(Locale.ROOT, "Best F1 %.4f at threshold %.2f", bestF1, bestT))
    if (inside.isNotEmpty() && negatives.isNotEmpty()) {
        appendLine(String.format(Locale.ROOT, "Best recall(in) - FPR(neg) %.4f at threshold %.2f", bestJ, bestJT))
    }
}
