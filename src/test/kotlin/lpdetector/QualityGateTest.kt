package lpdetector

import lpdetector.tools.Degrade
import lpdetector.tools.Sample
import org.junit.jupiter.api.AfterAll
import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertThrows
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import org.junit.jupiter.api.TestInstance
import java.awt.Color
import kotlin.math.abs
import kotlin.random.Random

/** The detector must say "unsuitable" instead of guessing, and measure plate conditions correctly. */
@TestInstance(TestInstance.Lifecycle.PER_CLASS)
class QualityGateTest {
    private val detector = Fixtures.classical()

    @AfterAll
    fun tearDown() = detector.close()

    private fun negativeScene() = Fixtures.negative(7001)

    private fun plateSample(seed: Int = 5004): Sample {
        val s = Fixtures.positive(seed, plateWidth = 190..200)
        return Sample(s.image, s.plates.single())
    }

    @Test
    fun `tiny image is unsuitable and containsLicensePlate refuses to guess`() {
        val img = Fixtures.solid(40, 30, Color.GRAY)
        val r = detector.detect(img)
        assertEquals(Verdict.IMAGE_UNSUITABLE, r.verdict)
        assertTrue(r.issues.any { it.condition == Condition.IMAGE_SIZE })
        assertThrows(UnsuitableImageException::class.java) { detector.containsLicensePlate(img) }
    }

    @Test
    fun `RETURN_FALSE policy answers false for an unsuitable image`() {
        Fixtures.classical(DetectorConfig(backend = BackendKind.CLASSICAL, unsuitablePolicy = UnsuitablePolicy.RETURN_FALSE)).use {
            assertFalse(it.containsLicensePlate(Fixtures.solid(40, 30, Color.GRAY)))
        }
    }

    @Test
    fun `underexposed scene without a plate is unsuitable, not NO_PLATE`() {
        val s = Sample(negativeScene().image, Box(0.0, 0.0, 160.0, 34.0))
        val dark = Degrade.exposure(s, -5.0, Random(1))
        val r = detector.detect(dark.image)
        assertEquals(Verdict.IMAGE_UNSUITABLE, r.verdict, "issues: ${r.issues}")
        assertTrue(r.issues.any { it.condition == Condition.UNDEREXPOSED })
    }

    @Test
    fun `blurred scene without a plate is unsuitable, not NO_PLATE`() {
        val s = Sample(negativeScene().image, Box(0.0, 0.0, 160.0, 34.0))
        val r = detector.detect(Degrade.gaussian(s, 4.0).image)
        assertEquals(Verdict.IMAGE_UNSUITABLE, r.verdict, "quality: ${r.quality}")
        assertTrue(r.issues.any { it.condition == Condition.BLUR_GLOBAL })
    }

    @Test
    fun `horizontally smeared scene is unsuitable`() {
        val s = Sample(negativeScene().image, Box(0.0, 0.0, 160.0, 34.0))
        val r = detector.detect(Degrade.motion(s, 12.0).image)
        assertEquals(Verdict.IMAGE_UNSUITABLE, r.verdict, "quality: ${r.quality}")
    }

    @Test
    fun `sharp, well exposed scene without a plate is a reliable NO_PLATE`() {
        val r = detector.detect(negativeScene().image)
        assertEquals(Verdict.NO_PLATE, r.verdict, "issues: ${r.issues}, quality: ${r.quality}")
    }

    @Test
    fun `featureless image cannot hide a plate`() {
        val r = detector.detect(Fixtures.solid(640, 480, Color(120, 120, 120)))
        assertEquals(Verdict.NO_PLATE, r.verdict)
    }

    @Test
    fun `measures a clean plate inside the envelope`() {
        val s = plateSample()
        val (m, violations) = detector.measureRegion(s.image, s.plate)
        assertTrue(m.michelsonContrast > 0.5, "contrast ${m.michelsonContrast}")
        assertTrue(m.visibleChars >= 6, "chars ${m.visibleChars}")
        assertEquals(UkPlate.CHAR_HEIGHT_TO_PLATE_WIDTH * s.plate.width, m.charHeightPx, 0.15 * m.charHeightPx)
        assertTrue(violations.isEmpty(), "violations $violations")
    }

    @Test
    fun `blur metric grows with blur and is expressed relative to the stroke`() {
        val s = plateSample()
        val stroke = UkPlate.STROKE_TO_PLATE_WIDTH * s.plate.width
        val values = listOf(0.0, 0.5, 1.0).map { k -> detector.measureRegion(Degrade.gaussian(s, k * stroke).image, s.plate).first.blurToStroke!! }
        assertTrue(values[0] < values[1] && values[1] < values[2], "blur/stroke $values")
        assertTrue(values[2] > 0.7, "sigma = 1 stroke measured as ${values[2]}")
    }

    @Test
    fun `occlusion and glare are visible in the metrics`() {
        val s = plateSample()
        val occluded = Degrade.occludeSide(s, 0.5, Random(2))
        assertTrue(detector.measureRegion(occluded.image, occluded.plate).first.visibleChars <= 4)
        val glared = Degrade.glare(s, 0.4, Random(3))
        assertTrue(detector.measureRegion(glared.image, glared.plate).first.glareFraction > 0.25)
    }

    @Test
    fun `roll is estimated from the character row`() {
        val s = plateSample()
        val rolled = Degrade.perspective(s, 0.0, 0.0, 10.0)
        val roll = detector.measureRegion(rolled.image, rolled.plate).first.rollDeg!!
        assertTrue(abs(abs(roll) - 10.0) < 3.0, "roll estimate $roll")
    }
}
