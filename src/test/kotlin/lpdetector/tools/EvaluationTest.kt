package lpdetector.tools

import lpdetector.DetectorConfig
import lpdetector.LicensePlateDetector
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.io.TempDir
import java.nio.file.Path

class EvaluationTest {
    @Test
    fun `metrics formulas`() {
        val m = Metrics(tp = 90, fp = 5, tn = 95, fn = 10, unsuitablePos = 3, unsuitableNeg = 2)
        assertEquals(90.0 / 95, m.precision, 1e-12)
        assertEquals(90.0 / 100, m.recall, 1e-12)
        assertEquals(5.0 / 100, m.falsePositiveRate, 1e-12)
        assertEquals(15.0 / 200, m.errorRate, 1e-12)
        assertEquals(5.0 / 205, m.unsuitableRate, 1e-12)
        assertEquals(90.0 / 103, m.strictRecall, 1e-12)
    }

    @Test
    fun `dataset loader reads positive and negative folders with YOLO labels`(@TempDir dir: Path) {
        generateSynthetic(dir, positives = 3, negatives = 2, seed = 5)
        val images = Dataset.load(dir)
        assertEquals(5, images.size)
        assertEquals(3, images.count { it.positive })
        assertTrue(images.filter { it.positive }.all { it.plates?.size == 1 })
    }

    @Test
    fun `end-to-end evaluation of a small synthetic folder`(@TempDir dir: Path) {
        generateSynthetic(dir, positives = 10, negatives = 10, seed = 9)
        val records = LicensePlateDetector(DetectorConfig(backend = lpdetector.BackendKind.CLASSICAL)).use { evaluate(it, Dataset.load(dir)) }
        val m = Metrics.ofVerdicts(records)
        assertEquals(20, m.total)
        assertTrue(m.recall >= 0.9, formatMetrics(m))
        assertTrue(report(records).contains("Threshold sweep"))
    }

    /**
     * Evaluates a real labelled folder when one is given:
     *   gradlew test --tests '*EvaluationTest*folder*' -Dlpd.eval.dir=data/test -Dlpd.eval.minPrecision=0.95 -Dlpd.eval.minRecall=0.9
     */
    @Test
    fun `folder evaluation meets the required precision and recall`() {
        val dir = System.getProperty("lpd.eval.dir")
        assumeTrue(dir != null, "set -Dlpd.eval.dir=<dataset> to run")
        val records = LicensePlateDetector(DetectorConfig.load()).use { evaluate(it, Dataset.load(Path.of(dir!!)), progress = true) }
        println(report(records))
        val m = Metrics.ofVerdicts(records)
        val minP = System.getProperty("lpd.eval.minPrecision", "0.95").toDouble()
        val minR = System.getProperty("lpd.eval.minRecall", "0.90").toDouble()
        assertTrue(m.precision >= minP, "precision ${m.precision} < $minP")
        assertTrue(m.recall >= minR, "recall ${m.recall} < $minR")
    }
}
