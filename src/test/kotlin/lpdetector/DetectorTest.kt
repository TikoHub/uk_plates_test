package lpdetector

import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.BeforeAll
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInstance

/**
 * Positive and negative examples for both backends. Synthetic scenes are generated with fixed seeds, so the
 * results are deterministic; rates are asserted rather than every single image because the ONNX model was
 * trained on real photos and is less confident on rendered scenes.
 */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
abstract class DetectorContract {
    protected lateinit var detector: LicensePlateDetector
    abstract fun create(): LicensePlateDetector
    abstract val minRecall: Double
    abstract val maxFalsePositiveRate: Double

    @BeforeAll
    fun setUp() {
        detector = create()
    }

    @AfterAll
    fun tearDown() {
        if (::detector.isInitialized) detector.close()
    }

    @Test
    fun `finds front and rear plates in synthetic scenes`() {
        val seeds = 5000 until 5040
        val found = seeds.count { seed ->
            val s = Fixtures.positive(seed)
            val r = detector.detect(s.image)
            r.verdict == Verdict.PLATE_PRESENT && r.plates.any { it.box.matches(s.plates.single()) }
        }
        val recall = found / seeds.count().toDouble()
        println("${detector.backendKind}: recall $recall")
        assertTrue(recall >= minRecall, "recall $recall < $minRecall")
    }

    @Test
    fun `rarely reports a plate on negatives`() {
        val seeds = 7000 until 7060
        val results = seeds.map { detector.detect(Fixtures.negative(it).image) }
        val fpr = results.count { it.verdict == Verdict.PLATE_PRESENT } / seeds.count().toDouble()
        println("${detector.backendKind}: FPR $fpr, unsuitable ${results.count { it.verdict == Verdict.IMAGE_UNSUITABLE }}")
        assertTrue(fpr <= maxFalsePositiveRate, "false positive rate $fpr > $maxFalsePositiveRate")
    }

    @Test
    fun `containsLicensePlate is true for a clear plate and false for an empty street`() {
        val positive = (5000 until 5040).map { Fixtures.positive(it) }.first { detector.detect(it.image).verdict == Verdict.PLATE_PRESENT }
        assertTrue(detector.containsLicensePlate(positive.image))
        val negative = (7000 until 7060).map { Fixtures.negative(it) }.first { detector.detect(it.image).verdict == Verdict.NO_PLATE }
        assertFalse(detector.containsLicensePlate(negative.image))
    }

    @Test
    fun `detect returns confidence and coordinates of the plate`() {
        val (s, r) = (5000 until 5040).asSequence()
            .map { Fixtures.positive(it, plateWidth = 180..200) }
            .map { it to detector.detect(it.image) }
            .first { it.second.verdict == Verdict.PLATE_PRESENT }
        val best = r.best ?: error("no candidate")
        assertTrue(r.confidence in 0.0..1.0)
        assertEquals(best.confidence, r.confidence, 1e-12)
        assertTrue(best.box.matches(s.plates.single()), "box ${best.box} vs truth ${s.plates.single()}")
        assertTrue(best.metrics.visibleChars >= 5, "visible chars ${best.metrics.visibleChars}")
        assertTrue(best.withinOperatingConditions, "violations: ${best.violations}")
    }
}

class ClassicalDetectorTest : DetectorContract() {
    override fun create() = Fixtures.classical()
    override val minRecall = 0.95
    override val maxFalsePositiveRate = 0.03
}

class OnnxDetectorTest : DetectorContract() {
    override fun create(): LicensePlateDetector {
        assumeTrue(Fixtures.modelAvailable, "ONNX model not found at ${Fixtures.defaultConfig.modelPath}; see README")
        return Fixtures.onnx()
    }

    override val minRecall = 0.7
    override val maxFalsePositiveRate = 0.03
}
