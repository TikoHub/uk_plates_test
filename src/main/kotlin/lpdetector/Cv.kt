package lpdetector

import org.bytedeco.javacpp.indexer.DoubleIndexer
import org.bytedeco.opencv.opencv_core.Mat
import org.bytedeco.opencv.opencv_core.Rect
import org.bytedeco.opencv.opencv_core.Size
import java.awt.image.BufferedImage
import java.awt.image.DataBufferByte
import kotlin.math.max
import kotlin.math.roundToInt
import org.bytedeco.opencv.global.opencv_core as core
import org.bytedeco.opencv.global.opencv_imgproc as imgproc

/** Small OpenCV helpers. All Mats are 8-bit BGR or 8-bit grayscale unless stated otherwise. */
internal object Cv {
    /** Returns [image] as TYPE_3BYTE_BGR with its own contiguous buffer, copying only when needed. */
    fun ensureBgr(image: BufferedImage): BufferedImage {
        val r = image.raster
        if (image.type == BufferedImage.TYPE_3BYTE_BGR && r.parent == null &&
            r.sampleModelTranslateX == 0 && r.sampleModelTranslateY == 0
        ) return image
        val out = BufferedImage(image.width, image.height, BufferedImage.TYPE_3BYTE_BGR)
        val g = out.createGraphics()
        g.drawImage(image, 0, 0, null)
        g.dispose()
        return out
    }

    fun toMat(image: BufferedImage): Mat {
        val img = ensureBgr(image)
        val data = (img.raster.dataBuffer as DataBufferByte).data
        val m = Mat(img.height, img.width, core.CV_8UC3)
        m.data().put(data, 0, data.size)
        return m
    }

    fun toImage(m: Mat): BufferedImage {
        require(m.depth() == core.CV_8U) { "8-bit Mat expected" }
        val type = when (m.channels()) {
            1 -> BufferedImage.TYPE_BYTE_GRAY
            3 -> BufferedImage.TYPE_3BYTE_BGR
            else -> error("Unsupported channel count ${m.channels()}")
        }
        val img = BufferedImage(m.cols(), m.rows(), type)
        val data = (img.raster.dataBuffer as DataBufferByte).data
        val c = if (m.isContinuous) m else m.clone()
        c.data().get(data, 0, data.size)
        return img
    }

    fun gray(bgr: Mat): Mat {
        if (bgr.channels() == 1) return bgr
        val g = Mat()
        imgproc.cvtColor(bgr, g, imgproc.COLOR_BGR2GRAY)
        return g
    }

    fun resize(m: Mat, width: Int, height: Int, interpolation: Int = imgproc.INTER_AREA): Mat {
        val out = Mat()
        imgproc.resize(m, out, Size(max(1, width), max(1, height)), 0.0, 0.0, interpolation)
        return out
    }

    fun scale(m: Mat, s: Double): Mat {
        if (s == 1.0) return m
        val interp = if (s < 1.0) imgproc.INTER_AREA else imgproc.INTER_LINEAR
        return resize(m, (m.cols() * s).roundToInt(), (m.rows() * s).roundToInt(), interp)
    }

    /** Raw bytes of [m] (row-major, interleaved channels). */
    fun bytes(m: Mat): ByteArray {
        val c = if (m.isContinuous) m else m.clone()
        val a = ByteArray((c.total() * c.channels()).toInt())
        c.data().get(a, 0, a.size)
        return a
    }

    fun histogram(gray: Mat): IntArray {
        val h = IntArray(256)
        for (b in bytes(gray)) h[b.toInt() and 0xFF]++
        return h
    }

    /** Smallest level L such that at least [p] of the pixels are <= L. */
    fun percentile(hist: IntArray, p: Double): Int {
        val total = hist.sum().toLong()
        if (total == 0L) return 0
        val target = p * total
        var acc = 0L
        for (i in 0..255) {
            acc += hist[i]
            if (acc >= target) return i
        }
        return 255
    }

    fun fractionAtLeast(hist: IntArray, level: Int): Double {
        val total = hist.sum().toDouble()
        if (total == 0.0) return 0.0
        var n = 0L
        for (i in level..255) n += hist[i]
        return n / total
    }

    fun fractionAtMost(hist: IntArray, level: Int): Double {
        val total = hist.sum().toDouble()
        if (total == 0.0) return 0.0
        var n = 0L
        for (i in 0..level) n += hist[i]
        return n / total
    }

    fun mean(hist: IntArray): Double {
        val total = hist.sum().toDouble()
        if (total == 0.0) return 0.0
        var s = 0.0
        for (i in 0..255) s += i.toDouble() * hist[i]
        return s / total
    }

    fun meanStd(m: Mat): Pair<Double, Double> {
        val mean = Mat()
        val std = Mat()
        core.meanStdDev(m, mean, std)
        val mi = mean.createIndexer<DoubleIndexer>()
        val si = std.createIndexer<DoubleIndexer>()
        val result = mi.get(0L) to si.get(0L)
        mi.release()
        si.release()
        return result
    }

    /** Variance of the 3x3 Laplacian (kernel [0 1 0; 1 -4 1; 0 1 0]). */
    fun laplacianVariance(gray: Mat): Double {
        val lap = Mat()
        imgproc.Laplacian(gray, lap, core.CV_64F)
        val sd = meanStd(lap).second
        return sd * sd
    }

    /**
     * Edge blur estimate in px. At an edge, a Gaussian-blurred step of height H has peak slope
     * H / (sigma * sqrt(2 pi)), so sigma = H / (slope * sqrt(2 pi)); H is the local max - min in a
     * [window] x [window] neighbourhood, the slope comes from the Sobel operator (/8). Computed at Canny edge
     * pixels with H >= [minStep]. The [percentile] is taken separately over edges with mostly horizontal and
     * mostly vertical gradients and the larger value is returned, so directional (motion) blur is caught.
     * Null when fewer than [minEdges] such pixels exist (no strong edges at all).
     * A perfectly sharp, pixel-sampled edge measures about 0.6-0.8 px.
     */
    fun edgeBlurSigma(gray: Mat, percentile: Double, window: Int = 11, minStep: Int = 40, minEdges: Int = 20): Double? {
        val gx = Mat()
        val gy = Mat()
        imgproc.Sobel(gray, gx, core.CV_32F, 1, 0)
        imgproc.Sobel(gray, gy, core.CV_32F, 0, 1)
        val kernel = imgproc.getStructuringElement(imgproc.MORPH_RECT, Size(window, window))
        val hi = Mat()
        val lo = Mat()
        imgproc.dilate(gray, hi, kernel)
        imgproc.erode(gray, lo, kernel)
        val edges = Mat()
        imgproc.Canny(gray, edges, 10.0, 30.0)
        val e = bytes(edges)
        val h = bytes(hi)
        val l = bytes(lo)
        val w = gray.cols()
        val fx = gx.createIndexer<org.bytedeco.javacpp.indexer.FloatIndexer>()
        val fy = gy.createIndexer<org.bytedeco.javacpp.indexer.FloatIndexer>()
        val alongX = ArrayList<Double>() // gradient mostly horizontal: vertical edges, blurred by horizontal motion
        val alongY = ArrayList<Double>()
        val k = kotlin.math.sqrt(2 * Math.PI)
        for (i in e.indices) {
            if (e[i].toInt() == 0) continue
            val step = (h[i].toInt() and 0xFF) - (l[i].toInt() and 0xFF)
            if (step < minStep) continue
            val y = (i / w).toLong()
            val x = (i % w).toLong()
            val dx = fx.get(y, x).toDouble()
            val dy = fy.get(y, x).toDouble()
            val slope = kotlin.math.hypot(dx, dy) / 8.0
            if (slope <= 0) continue
            (if (kotlin.math.abs(dx) >= kotlin.math.abs(dy)) alongX else alongY) += step / (slope * k)
        }
        fx.release()
        fy.release()
        if (alongX.size + alongY.size < minEdges) return null
        return listOf(alongX, alongY)
            .filter { it.size >= minEdges / 2 }
            .maxOfOrNull { s -> s.sort(); s[((s.size - 1) * percentile).roundToInt()] }
    }

    /**
     * Sensor-noise sigma in grey levels (J. Immerkaer, "Fast Noise Variance Estimation", 1996):
     * sigma = sqrt(pi/2) / (6 (W-2)(H-2)) * sum |I * N|, N = [1 -2 1; -2 4 -2; 1 -2 1].
     * Only pixels away from strong edges are used, so scene texture inflates the estimate less.
     */
    fun noiseSigma(gray: Mat): Double {
        val kernel = Mat(3, 3, core.CV_32F)
        val k = floatArrayOf(1f, -2f, 1f, -2f, 4f, -2f, 1f, -2f, 1f)
        val ki = kernel.createIndexer<org.bytedeco.javacpp.indexer.FloatIndexer>()
        for (i in 0 until 9) ki.put((i / 3).toLong(), (i % 3).toLong(), k[i])
        ki.release()
        val response = Mat()
        imgproc.filter2D(gray, response, core.CV_32F, kernel)
        val edges = Mat()
        imgproc.Canny(gray, edges, 30.0, 90.0)
        val wide = Mat()
        imgproc.dilate(edges, wide, imgproc.getStructuringElement(imgproc.MORPH_RECT, Size(5, 5)))
        val mask = bytes(wide)
        val w = gray.cols()
        val h = gray.rows()
        val ri = response.createIndexer<org.bytedeco.javacpp.indexer.FloatIndexer>()
        var sum = 0.0
        var n = 0L
        for (y in 1 until h - 1) for (x in 1 until w - 1) {
            if (mask[y * w + x].toInt() != 0) continue
            sum += kotlin.math.abs(ri.get(y.toLong(), x.toLong()).toDouble())
            n++
        }
        ri.release()
        if (n == 0L) return 0.0
        return kotlin.math.sqrt(Math.PI / 2) * sum / (6.0 * n)
    }

    /** Integer ROI for [box] clipped to the image, or null if empty. */
    fun rect(box: Box, imageWidth: Int, imageHeight: Int): Rect? {
        val x1 = box.x.toInt().coerceIn(0, imageWidth)
        val y1 = box.y.toInt().coerceIn(0, imageHeight)
        val x2 = kotlin.math.ceil(box.x2).toInt().coerceIn(0, imageWidth)
        val y2 = kotlin.math.ceil(box.y2).toInt().coerceIn(0, imageHeight)
        if (x2 - x1 < 1 || y2 - y1 < 1) return null
        return Rect(x1, y1, x2 - x1, y2 - y1)
    }

    fun roi(m: Mat, r: Rect): Mat = Mat(m, r)

    /** True when the image carries (almost) no colour information, e.g. an IR / night camera frame. */
    fun isGrayscale(bgr: Mat): Boolean {
        if (bgr.channels() == 1) return true
        val small = if (bgr.cols() > 160) scale(bgr, 160.0 / bgr.cols()) else bgr
        val b = bytes(small)
        var diff = 0L
        var i = 0
        while (i + 2 < b.size) {
            val bl = b[i].toInt() and 0xFF
            val gr = b[i + 1].toInt() and 0xFF
            val rd = b[i + 2].toInt() and 0xFF
            diff += kotlin.math.abs(bl - gr) + kotlin.math.abs(gr - rd)
            i += 3
        }
        return diff.toDouble() / (b.size / 3) < 4.0
    }
}
