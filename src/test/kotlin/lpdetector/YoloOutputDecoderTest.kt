package lpdetector

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Test

class YoloOutputDecoderTest {
    @Test
    fun `end2end rows are batch, x1, y1, x2, y2, class, score`() {
        val data = floatArrayOf(
            0f, 10f, 20f, 110f, 42f, 0f, 0.9f,
            0f, 300f, 300f, 340f, 310f, 0f, 0.05f,
        )
        val d = YoloOutputDecoder.decode(data, longArrayOf(2, 7), OutputFormat.AUTO, 0.1)
        assertEquals(1, d.size)
        assertEquals(Box(10.0, 20.0, 100.0, 22.0), d[0].box)
        assertEquals(0.9, d[0].score, 1e-6)
    }

    @Test
    fun `ultralytics nms rows are x1, y1, x2, y2, score, class`() {
        val data = floatArrayOf(5f, 5f, 55f, 16f, 0.8f, 0f)
        val d = YoloOutputDecoder.decode(data, longArrayOf(1, 1, 6), OutputFormat.AUTO, 0.1)
        assertEquals(Box(5.0, 5.0, 50.0, 11.0), d.single().box)
    }

    @Test
    fun `raw channels-first output is decoded and suppressed`() {
        // [1, 5, 8]: rows cx, cy, w, h, score; eight anchors (real models have thousands, more than channels),
        // two of them overlapping, five below the score threshold.
        val cx = floatArrayOf(100f, 102f, 400f, 10f, 20f, 30f, 40f, 50f)
        val cy = floatArrayOf(50f, 51f, 200f, 10f, 20f, 30f, 40f, 50f)
        val w = floatArrayOf(80f, 80f, 60f, 5f, 5f, 5f, 5f, 5f)
        val h = floatArrayOf(18f, 18f, 13f, 5f, 5f, 5f, 5f, 5f)
        val s = floatArrayOf(0.9f, 0.6f, 0.7f, 0.01f, 0.02f, 0.03f, 0.04f, 0.05f)
        val data = cx + cy + w + h + s
        val d = YoloOutputDecoder.decode(data, longArrayOf(1, 5, 8), OutputFormat.AUTO, 0.25)
        assertEquals(listOf(0.9f, 0.7f), d.map { it.score.toFloat() })
        assertEquals(Box(60.0, 41.0, 80.0, 18.0), d[0].box)
    }

    @Test
    fun `format is inferred from the output shape`() {
        assertEquals(OutputFormat.END2END, YoloOutputDecoder.inferFormat(listOf(0, 7)))
        assertEquals(OutputFormat.XYXY_SCORE_CLASS, YoloOutputDecoder.inferFormat(listOf(1, 300, 6)))
        assertEquals(OutputFormat.RAW_YOLO, YoloOutputDecoder.inferFormat(listOf(1, 5, 8400)))
    }
}
