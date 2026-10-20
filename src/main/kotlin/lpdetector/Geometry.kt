package lpdetector

import kotlin.math.max
import kotlin.math.min

/** A point in image pixel coordinates. */
data class Pt(val x: Double, val y: Double)

/** Axis-aligned box in image pixel coordinates (x, y = top-left corner). */
data class Box(val x: Double, val y: Double, val width: Double, val height: Double) {
    val x2: Double get() = x + width
    val y2: Double get() = y + height
    val centerX: Double get() = x + width / 2
    val centerY: Double get() = y + height / 2
    val area: Double get() = max(0.0, width) * max(0.0, height)
    val aspect: Double get() = if (height <= 0) 0.0 else width / height

    fun iou(other: Box): Double {
        val ix = max(0.0, min(x2, other.x2) - max(x, other.x))
        val iy = max(0.0, min(y2, other.y2) - max(y, other.y))
        val inter = ix * iy
        val union = area + other.area - inter
        return if (union <= 0) 0.0 else inter / union
    }

    fun contains(px: Double, py: Double): Boolean = px in x..x2 && py in y..y2

    /**
     * Whether this detection localises [truth]: IoU >= 0.3, or the two boxes contain each other's centres
     * (lenient for rotated plates, whose axis-aligned boxes differ between detectors and annotators).
     */
    fun matches(truth: Box): Boolean =
        iou(truth) >= 0.3 || (truth.contains(centerX, centerY) && contains(truth.centerX, truth.centerY))

    fun scaled(s: Double): Box = Box(x * s, y * s, width * s, height * s)

    fun translated(dx: Double, dy: Double): Box = Box(x + dx, y + dy, width, height)

    /** Grows the box by [fx] of its width on each side and [fy] of its height on top and bottom. */
    fun expanded(fx: Double, fy: Double): Box =
        Box(x - width * fx, y - height * fy, width * (1 + 2 * fx), height * (1 + 2 * fy))

    fun clippedTo(imageWidth: Int, imageHeight: Int): Box {
        val nx = x.coerceIn(0.0, imageWidth.toDouble())
        val ny = y.coerceIn(0.0, imageHeight.toDouble())
        val nx2 = x2.coerceIn(0.0, imageWidth.toDouble())
        val ny2 = y2.coerceIn(0.0, imageHeight.toDouble())
        return Box(nx, ny, nx2 - nx, ny2 - ny)
    }

    override fun toString(): String = "Box(x=%.1f, y=%.1f, w=%.1f, h=%.1f)".format(x, y, width, height)

    companion object {
        fun ofCorners(x1: Double, y1: Double, x2: Double, y2: Double): Box = Box(x1, y1, x2 - x1, y2 - y1)

        fun bounding(points: List<Pt>): Box = ofCorners(
            points.minOf { it.x }, points.minOf { it.y }, points.maxOf { it.x }, points.maxOf { it.y },
        )
    }
}

/** Greedy non-maximum suppression; keeps the highest-scoring item of every overlapping group. */
internal fun <T> nonMaxSuppression(items: List<T>, iouThreshold: Double, box: (T) -> Box, score: (T) -> Double): List<T> {
    val sorted = items.sortedByDescending(score)
    val kept = ArrayList<T>()
    for (item in sorted) {
        if (kept.none { box(it).iou(box(item)) > iouThreshold }) kept += item
    }
    return kept
}
