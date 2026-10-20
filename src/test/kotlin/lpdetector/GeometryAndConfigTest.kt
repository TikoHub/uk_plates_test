package lpdetector

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertFalse
import org.junit.jupiter.api.Assertions.assertNull
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import java.util.Properties

class GeometryAndConfigTest {
    @Test
    fun `iou of identical, disjoint and half-overlapping boxes`() {
        val a = Box(0.0, 0.0, 10.0, 10.0)
        assertEquals(1.0, a.iou(a), 1e-9)
        assertEquals(0.0, a.iou(Box(20.0, 20.0, 5.0, 5.0)), 1e-9)
        assertEquals(50.0 / 150.0, a.iou(Box(5.0, 0.0, 10.0, 10.0)), 1e-9)
    }

    @Test
    fun `matches accepts a loose box around a rotated plate but not a distant box`() {
        val truth = Box(100.0, 100.0, 100.0, 22.0)
        assertTrue(Box(95.0, 90.0, 110.0, 45.0).matches(truth))
        assertFalse(Box(300.0, 100.0, 100.0, 22.0).matches(truth))
    }

    @Test
    fun `non-max suppression keeps the best of overlapping boxes`() {
        val boxes = listOf(Box(0.0, 0.0, 10.0, 10.0) to 0.9, Box(1.0, 1.0, 10.0, 10.0) to 0.8, Box(50.0, 50.0, 10.0, 10.0) to 0.7)
        val kept = nonMaxSuppression(boxes, 0.5, { it.first }, { it.second })
        assertEquals(listOf(0.9, 0.7), kept.map { it.second })
    }

    @Test
    fun `UK geometry constants`() {
        assertEquals(4.68, UkPlate.ASPECT, 0.01)
        assertEquals(438.0, UkPlate.ROW_LENGTH_MM, 1e-9)
        assertEquals(0.152, UkPlate.CHAR_HEIGHT_TO_PLATE_WIDTH, 0.001)
    }

    @Test
    fun `properties override defaults and limits`() {
        val p = Properties()
        p.setProperty("backend", "classical")
        p.setProperty("threshold", "0.7")
        p.setProperty("unsuitablePolicy", "return_false")
        p.setProperty("limits.minPlateWidthPx", "120")
        val c = DetectorConfig.fromProperties(p)
        assertEquals(BackendKind.CLASSICAL, c.resolveBackend())
        assertEquals(0.7, c.thresholdFor(BackendKind.CLASSICAL))
        assertEquals(UnsuitablePolicy.RETURN_FALSE, c.unsuitablePolicy)
        assertEquals(120.0, c.limitsFor(BackendKind.CLASSICAL).minPlateWidthPx)
        assertEquals(OperatingLimits.defaultsFor(BackendKind.CLASSICAL).maxRollDeg, c.limitsFor(BackendKind.CLASSICAL).maxRollDeg)
    }

    @Test
    fun `auto backend falls back to classical without a model file`() {
        val c = DetectorConfig.fromProperties(Properties().apply { setProperty("onnx.modelPath", "no/such/model.onnx") })
        assertNull(c.backend)
        assertEquals(BackendKind.CLASSICAL, c.resolveBackend())
    }
}
