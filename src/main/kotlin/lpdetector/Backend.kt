package lpdetector

import org.bytedeco.opencv.opencv_core.Mat

/** A raw plate candidate from a backend, in source-image pixels. */
data class RawDetection(val box: Box, val score: Double, val corners: List<Pt>? = null)

/** A detection engine. Implementations must be safe to call from several threads. */
interface PlateBackend : AutoCloseable {
    val kind: BackendKind
    val name: String

    /** Factor by which the backend rescales an image of this size before detection. */
    fun inputScale(width: Int, height: Int): Double

    /** Detects plates in an 8-bit BGR image; returns candidates with score >= [minScore]. */
    fun detect(bgr: Mat, minScore: Double): List<RawDetection>

    override fun close() {}
}
