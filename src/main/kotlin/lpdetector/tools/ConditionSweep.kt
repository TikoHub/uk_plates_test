package lpdetector.tools

import lpdetector.Box
import lpdetector.DetectionResult
import lpdetector.DetectorConfig
import lpdetector.LicensePlateDetector
import lpdetector.PlateMetrics
import lpdetector.UkPlate
import lpdetector.Verdict
import lpdetector.synth.SceneGenerator
import java.nio.file.Files
import java.nio.file.Path
import java.util.Locale
import kotlin.random.Random

/**
 * Measures how recall degrades as one operating condition is pushed, all others nominal ("one factor at a
 * time"), and then validates the whole envelope with random combinations of conditions inside the limits.
 *
 *   gradlew sweep --args="--synthetic 60"                     # synthetic UK plates
 *   gradlew sweep --args="--dir data/real --limit 200"        # your positives with YOLO box labels
 *   options: --sweeps PLATE_WIDTH,GAUSSIAN_BLUR (or none)  --envelope 300  --no-baseline-filter  --out dir  --config file
 *            --skip 300  (with --dir: ignore the first 300 positives, e.g. those used for calibration)
 *            --dump 3  (save the first 3 degraded images per level with detections drawn, to <out>/images)
 *
 * By default only plates the detector finds in the undegraded image are used, so the tables show the effect
 * of each condition rather than the detector's baseline recall on that data (reported separately).
 *
 * Per level the report gives: detector recall (a matching candidate >= threshold), the verdict split
 * (PRESENT / NO_PLATE / UNSUITABLE) and the conditions measured on the ground-truth plate region.
 * NO_PLATE on a positive is a silent miss; inside the envelope it should not happen.
 */
fun main(argv: Array<String>) {
    val args = Args(argv)
    val config = DetectorConfig.load(args.path("config"))
    val seed = args.int("seed", 3)
    val samples: List<Sample> = args.path("dir")?.let { dir ->
        Dataset.load(dir).filter { it.positive && !it.plates.isNullOrEmpty() }.drop(args.int("skip", 0)).take(args.int("limit", Int.MAX_VALUE))
            .flatMap { img -> val image = Dataset.readImage(img.path); img.plates!!.take(1).map { Sample(image, it) } }
    } ?: (0 until args.int("synthetic", 60)).map { i ->
        val s = SceneGenerator.positive(Random(seed * 7919L + i), plateWidth = 160..220)
        Sample(s.image, s.plates.single())
    }
    val negatives = (0 until args.int("negatives", 60)).map { i -> SceneGenerator.negative(Random(seed * 104729L + i)).image }
    val sweeps = when (val s = args.string("sweeps")) {
        null -> Degradation.entries
        "none" -> emptyList()
        else -> s.split(',').map { Degradation.valueOf(it.trim().uppercase()) }
    }
    val envelopeRuns = args.int("envelope", 300)

    LicensePlateDetector(config).use { detector ->
        val out = args.path("out") ?: Path.of("build", "reports", "sweep-${detector.backendKind.name.lowercase()}")
        Files.createDirectories(out)
        val report = StringBuilder()
        report.appendLine("# Condition sweep: ${detector.backendKind}, threshold ${detector.threshold}")
        report.appendLine()

        val baseline = samples.map { s -> s to hit(detector.detect(s.image), s.plate, detector.threshold) }
        val baseRecall = baseline.count { it.second } / samples.size.toDouble()
        val used = if (args.flag("no-baseline-filter")) samples else baseline.filter { it.second }.map { it.first }
        val negResults = negatives.map { detector.detect(it) }
        report.appendLine(String.format(Locale.ROOT,
            "Positives: %d, baseline recall %.3f; sweeps use %d plates. Negatives: %d, PRESENT %.3f, UNSUITABLE %.3f.",
            samples.size, baseRecall, used.size, negatives.size,
            negResults.count { it.verdict == Verdict.PLATE_PRESENT } / negatives.size.toDouble(),
            negResults.count { it.verdict == Verdict.IMAGE_UNSUITABLE } / negatives.size.toDouble()))
        report.appendLine()
        println(report)

        for (d in sweeps) {
            val table = sweep(detector, d, used, seed, args.int("dump", 0), out)
            report.append(table)
            println(table)
        }
        if (envelopeRuns > 0) {
            val env = envelope(detector, used, envelopeRuns, seed, args.int("dump", 0), out)
            report.append(env)
            println(env)
        }
        Files.writeString(out.resolve("sweep.md"), report.toString())
        println("Report written to ${out.resolve("sweep.md").toAbsolutePath()}")
    }
}

private fun hit(r: DetectionResult, truth: Box, threshold: Double): Boolean =
    r.candidates.any { it.confidence >= threshold && it.box.matches(truth) }

private class Acc {
    var n = 0
    var hits = 0
    var present = 0
    var noPlate = 0
    var unsuitable = 0
    val metrics = ArrayList<PlateMetrics>()
    val globalBlur = ArrayList<Double>()
    val meanLuma = ArrayList<Double>()
    val noise = ArrayList<Double>()

    fun add(r: DetectionResult, truth: Box, threshold: Double, m: PlateMetrics) {
        n++
        if (hit(r, truth, threshold)) hits++
        when (r.verdict) {
            Verdict.PLATE_PRESENT -> present++
            Verdict.NO_PLATE -> noPlate++
            Verdict.IMAGE_UNSUITABLE -> unsuitable++
        }
        metrics += m
        r.quality.blurSigmaPx?.let { globalBlur += it }
        meanLuma += r.quality.meanLuma
        noise += r.quality.noiseSigma
    }

    fun row(level: String): String {
        fun avg(f: (PlateMetrics) -> Double?) = metrics.mapNotNull(f).let { if (it.isEmpty()) Double.NaN else it.average() }
        fun med(f: (PlateMetrics) -> Double?) = metrics.mapNotNull(f).sorted().let { if (it.isEmpty()) Double.NaN else it[it.size / 2] }
        return String.format(Locale.ROOT,
            "| %s | %.3f | %.3f | %.3f | %.3f | %.0f | %.1f | %.1f | %.2f | %.0f | %.0f | %.2f | %.2f | %.2f | %.0f | %.0f | %.0f | %.2f | %.0f | %.1f |",
            level, hits / n.toDouble(), present / n.toDouble(), noPlate / n.toDouble(), unsuitable / n.toDouble(),
            med { it.widthPx }, med { it.charHeightPx }, avg { it.visibleChars.toDouble() }, med { it.michelsonContrast }, med { it.lumaDelta },
            med { it.backgroundLuma }, med { it.blurToStroke }, med { it.glareFraction }, med { it.frameFraction },
            med { it.rollDeg?.let { r -> kotlin.math.abs(r) } }, med { it.yawDeg }, med { it.pitchDeg },
            globalBlur.sorted().let { if (it.isEmpty()) Double.NaN else it[it.size / 2] }, meanLuma.average(), noise.sorted()[n / 2])
    }

    companion object {
        const val HEADER = "| level | det. recall | PRESENT | NO_PLATE | UNSUITABLE | width px | char h px | chars | Michelson | dL | bg L | blur/stroke | glare | frame frac | roll est | yaw est | pitch est | img blur px | mean L | noise |\n" +
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    }
}

private fun sweep(detector: LicensePlateDetector, d: Degradation, samples: List<Sample>, seed: Int, dump: Int, out: Path): String = buildString {
    appendLine("## ${d.name} (${d.unit})")
    appendLine()
    appendLine(Acc.HEADER)
    for (level in d.levels) {
        val acc = Acc()
        samples.forEachIndexed { i, s ->
            val g = d.apply(s, level, Random(seed * 31L + i))
            val r = detector.detect(g.image)
            if (i < dump) {
                val dir = Files.createDirectories(out.resolve("images").resolve(d.name.lowercase()))
                javax.imageio.ImageIO.write(drawDebug(g.image, r), "png", dir.resolve("${fmt(level)}_$i.png").toFile())
            }
            acc.add(r, g.plate, detector.threshold, detector.measureRegion(g.image, g.plate).first)
        }
        appendLine(acc.row(fmt(level)))
    }
    appendLine()
}

/** Sampling ranges of the joint validation; deliberately wider than the limits so both sides are covered. */
private data class Ranges(
    val minWidth: Double, val maxBlur: Double, val maxMotion: Double, val minContrast: Double,
    val minEv: Double, val maxEv: Double, val maxGlare: Double, val maxOcclusion: Double,
    val maxRoll: Double, val maxYaw: Double, val maxPitch: Double, val maxNoise: Double,
)

/**
 * Joint validation of the guarantee. Random combinations of all degradations are drawn from wide ranges;
 * each result is classified by the conditions *measured* on the ground-truth plate (QualityGate, the same
 * code the detector uses) plus the global image checks:
 *  - inside the envelope (no violation): the plate must be found; NO_PLATE or UNSUITABLE here are failures;
 *  - outside: an honest answer is PLATE_PRESENT or IMAGE_UNSUITABLE, NO_PLATE is a silent miss.
 */
private fun envelope(detector: LicensePlateDetector, samples: List<Sample>, runs: Int, seed: Int, dump: Int, out: Path): String = buildString {
    val l = detector.limits
    val e = Ranges(
        minWidth = 40.0, maxBlur = 0.5, maxMotion = 0.5, minContrast = 0.3,
        minEv = -4.0, maxEv = 3.0, maxGlare = 0.25, maxOcclusion = 0.4, maxRoll = 25.0, maxYaw = 60.0, maxPitch = 50.0, maxNoise = 20.0,
    )
    // Per-sample measurements, for calibrating the limits (scripts/calibrate_limits.py).
    val csv = ArrayList<String>()
    csv += "width_param,roll_param,yaw_param,pitch_param,contrast_param,ev_param,glare_param,occlusion_param,blur_param,motion_param,noise_param," +
        "width_px,detector_width_px,frame_fraction,char_h,chars,michelson,luma_delta,bg_luma,blur_stroke,glare,roll,yaw,pitch," +
        "mean_luma,saturated,img_blur_px,img_blur_rel,noise,verdict,found,confidence"
    appendLine("## Joint validation: $runs random combinations, classified by measured conditions")
    appendLine()
    appendLine("Sampling ranges: $e")
    appendLine()
    var inside = 0
    var insideHits = 0
    var insideUnsuitable = 0
    var insideNoPlate = 0
    var outside = 0
    var outsideHonest = 0
    var outsideSilent = 0
    val violationCounts = HashMap<String, Int>()
    val failures = ArrayList<String>()
    val rnd = Random(seed * 65537L)
    repeat(runs) { i ->
        var s = samples[i % samples.size]
        // Each factor stays nominal with probability 1/2, so mild combinations are well represented too.
        fun f(nominal: Double, from: Double, to: Double) = if (rnd.nextBoolean()) nominal else rnd.nextDouble(from, to)
        fun signed(max: Double) = f(0.0, 0.0, max) * if (rnd.nextBoolean()) 1 else -1
        val p = linkedMapOf(
            "width" to f(s.plate.width, e.minWidth, maxOf(e.minWidth + 1, s.plate.width)),
            "roll" to signed(e.maxRoll),
            "yaw" to signed(e.maxYaw),
            "pitch" to signed(e.maxPitch),
            "contrast" to f(1.0, e.minContrast, 1.0),
            "ev" to f(0.0, e.minEv, e.maxEv),
            "glare" to f(0.0, 0.0, e.maxGlare),
            "occlusion" to f(0.0, 0.0, e.maxOcclusion),
            "blur" to f(0.0, 0.0, e.maxBlur),
            "motion" to f(0.0, 0.0, e.maxMotion),
            "noise" to f(0.0, 0.0, e.maxNoise),
        )
        val r2 = Random(seed * 13L + i)
        // Plate-surface effects first (on the frontal plate), then viewing geometry, then camera effects.
        s = Degradation.PLATE_WIDTH.apply(s, p.getValue("width"), r2)
        s = Degradation.CONTRAST.apply(s, p.getValue("contrast"), r2)
        s = Degradation.GLARE.apply(s, p.getValue("glare"), r2)
        s = Degradation.OCCLUSION_SIDE.apply(s, p.getValue("occlusion"), r2)
        s = Degrade.perspective(s, p.getValue("yaw"), p.getValue("pitch"), p.getValue("roll"))
        s = Degradation.GAUSSIAN_BLUR.apply(s, p.getValue("blur"), r2)
        s = Degradation.MOTION_BLUR.apply(s, p.getValue("motion"), r2)
        s = Degradation.EXPOSURE.apply(s, p.getValue("ev"), r2)
        s = Degradation.NOISE.apply(s, p.getValue("noise"), r2)
        val r = detector.detect(s.image)
        val (m, plateViolations) = detector.measureRegion(s.image, s.plate)
        val violations = plateViolations + r.imageIssues
        val found = r.verdict == Verdict.PLATE_PRESENT && hit(r, s.plate, detector.threshold)
        val q = r.quality
        csv += (p.values.map { "%.4f".format(Locale.ROOT, it) } + listOf(
            m.widthPx, m.detectorWidthPx, m.frameFraction, m.charHeightPx, m.visibleChars.toDouble(), m.michelsonContrast, m.lumaDelta, m.backgroundLuma,
            m.blurToStroke ?: 9.0, m.glareFraction, kotlin.math.abs(m.rollDeg ?: 0.0), m.yawDeg ?: 0.0, m.pitchDeg ?: 0.0,
            q.meanLuma, q.saturatedFraction, q.blurSigmaPx ?: 0.0,
            // Global blur relative to the stroke of a minimum-width plate (what the global check compares).
            (q.blurSigmaPx ?: 0.0) / (UkPlate.STROKE_TO_PLATE_WIDTH * r.guaranteedMinPlateWidthPx), q.noiseSigma,
        ).map { "%.4f".format(Locale.ROOT, it) } + listOf(r.verdict.name, found.toString(), "%.4f".format(Locale.ROOT, r.confidence))).joinToString(",")
        if (violations.isEmpty()) {
            inside++
            if (found) insideHits++
            if (r.verdict == Verdict.IMAGE_UNSUITABLE) insideUnsuitable++
            if (r.verdict == Verdict.NO_PLATE) insideNoPlate++
            if (!found) {
                if (failures.size < dump) {
                    val dir = Files.createDirectories(out.resolve("images").resolve("envelope"))
                    javax.imageio.ImageIO.write(drawDebug(s.image, r), "png", dir.resolve("fail_${failures.size}.png").toFile())
                }
                if (failures.size < 20) failures += "${r.verdict} conf=%.2f ".format(Locale.ROOT, r.confidence) +
                    p.entries.joinToString(" ") { "%s=%.2f".format(Locale.ROOT, it.key, it.value) } +
                    String.format(Locale.ROOT, " | measured: w=%.0f chars=%d M=%.2f dL=%.0f blur=%.2f glare=%.2f roll=%s",
                        m.widthPx, m.visibleChars, m.michelsonContrast, m.lumaDelta, m.blurToStroke ?: Double.NaN, m.glareFraction,
                        m.rollDeg?.let { "%.0f".format(Locale.ROOT, it) }) +
                    (if (r.issues.isNotEmpty()) "  issues: " + r.issues.joinToString { it.condition.name } else "")
            }
        } else {
            outside++
            if (r.verdict == Verdict.NO_PLATE) outsideSilent++ else outsideHonest++
            violations.map { it.condition.name }.distinct().forEach { violationCounts.merge(it, 1, Int::plus) }
        }
    }
    appendLine(String.format(Locale.ROOT,
        "**Inside the envelope:** %d samples, plate found %.4f, IMAGE_UNSUITABLE %.4f, NO_PLATE (silent miss) %.4f",
        inside, insideHits / maxOf(1, inside).toDouble(), insideUnsuitable / maxOf(1, inside).toDouble(), insideNoPlate / maxOf(1, inside).toDouble()))
    appendLine()
    appendLine(String.format(Locale.ROOT,
        "**Outside the envelope:** %d samples, honest answer (PRESENT or UNSUITABLE) %.4f, silent miss (NO_PLATE) %.4f",
        outside, outsideHonest / maxOf(1, outside).toDouble(), outsideSilent / maxOf(1, outside).toDouble()))
    appendLine()
    appendLine("Violated conditions outside the envelope: " +
        violationCounts.entries.sortedByDescending { it.value }.joinToString { "${it.key}=${it.value}" })
    if (failures.isNotEmpty()) {
        appendLine()
        appendLine("Failures inside the envelope:")
        failures.forEach { appendLine("- $it") }
    }
    appendLine()
    Files.write(out.resolve("joint.csv"), csv)
    appendLine("Per-sample measurements: ${out.resolve("joint.csv")}")
    appendLine()
}

private fun fmt(v: Double): String = if (v == Math.floor(v)) "%.0f".format(Locale.ROOT, v) else "%.2f".format(Locale.ROOT, v)
