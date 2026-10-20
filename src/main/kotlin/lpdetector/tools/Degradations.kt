package lpdetector.tools

import lpdetector.Box
import lpdetector.Cv
import lpdetector.Pt
import lpdetector.UkPlate
import org.bytedeco.javacpp.PointerScope
import org.bytedeco.javacpp.indexer.FloatIndexer
import org.bytedeco.opencv.opencv_core.Mat
import org.bytedeco.opencv.opencv_core.Scalar
import org.bytedeco.opencv.opencv_core.Size
import java.awt.image.BufferedImage
import java.awt.image.DataBufferByte
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random
import org.bytedeco.opencv.global.opencv_core as core
import org.bytedeco.opencv.global.opencv_imgproc as imgproc

/** An image with its ground-truth plate box. */
data class Sample(val image: BufferedImage, val plate: Box)

/**
 * One controlled degradation, parameterised by a level. Levels are physical where possible: plate width in px,
 * blur sigma as a fraction of the character stroke, angles in degrees, exposure in EV, coverage as a fraction.
 */
enum class Degradation(val unit: String, val levels: List<Double>) {
    /** Resize the whole image so that the plate is this many px wide. */
    PLATE_WIDTH("plate width, px", listOf(200.0, 128.0, 96.0, 80.0, 64.0, 56.0, 48.0, 40.0, 32.0, 24.0, 16.0)),

    /** Gaussian blur; sigma = level x stroke width (stroke = 2.7% of plate width). */
    GAUSSIAN_BLUR("sigma / stroke width", listOf(0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)),

    /** Horizontal motion blur; kernel length = level x character width (9.6% of plate width). */
    MOTION_BLUR("length / char width", listOf(0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)),

    /** Plate region contrast scaled towards its mean by this factor (dirty / faded plate, haze). */
    CONTRAST("contrast factor", listOf(1.0, 0.6, 0.45, 0.35, 0.25, 0.18, 0.12, 0.08)),

    /** Exposure change in EV (linear-light gain 2^EV, then clipping and sensor noise sigma = 2). */
    EXPOSURE("EV", listOf(-5.0, -4.0, -3.5, -3.0, -2.5, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0)),

    /** Specular glare: a saturated soft ellipse covering this fraction of the plate area. */
    GLARE("plate area covered", listOf(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)),

    /** Occluder (mud-coloured) covering this fraction of the plate width from one side. */
    OCCLUSION_SIDE("plate width covered", listOf(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)),

    /** Mud / snow spots covering about this fraction of the plate area. */
    OCCLUSION_SPOTS("plate area covered", listOf(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)),

    /** In-plane rotation about the plate centre, degrees. */
    ROLL("degrees", listOf(0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0)),

    /** Rotation of the plate plane about its vertical axis (camera to the side), degrees. */
    YAW("degrees", listOf(0.0, 15.0, 30.0, 40.0, 50.0, 60.0, 70.0)),

    /** Rotation about the horizontal axis (camera above/below), degrees. */
    PITCH("degrees", listOf(0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0)),

    /** Additive Gaussian sensor noise, sigma in grey levels. */
    NOISE("sigma, grey levels", listOf(0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0)),

    /** Crop around the plate so that it occupies this fraction of the frame width. */
    FRAME_FRACTION("plate width / frame width", listOf(0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0)),

    /** 0 = colour, 1 = monochrome (IR / night camera). */
    MONOCHROME("monochrome", listOf(0.0, 1.0));

    fun apply(s: Sample, level: Double, rnd: Random): Sample = PointerScope().use {
        when (this) {
            PLATE_WIDTH -> Degrade.scale(s, level / s.plate.width)
            GAUSSIAN_BLUR -> Degrade.gaussian(s, level * UkPlate.STROKE_TO_PLATE_WIDTH * s.plate.width)
            MOTION_BLUR -> Degrade.motion(s, level * UkPlate.CHAR_WIDTH_MM / UkPlate.WIDTH_MM * s.plate.width)
            CONTRAST -> Degrade.contrast(s, level)
            EXPOSURE -> Degrade.exposure(s, level, rnd)
            GLARE -> Degrade.glare(s, level, rnd)
            OCCLUSION_SIDE -> Degrade.occludeSide(s, level, rnd)
            OCCLUSION_SPOTS -> Degrade.occludeSpots(s, level, rnd)
            ROLL -> Degrade.perspective(s, 0.0, 0.0, level)
            YAW -> Degrade.perspective(s, level, 0.0, 0.0)
            PITCH -> Degrade.perspective(s, 0.0, level, 0.0)
            NOISE -> Degrade.noise(s, level, rnd)
            FRAME_FRACTION -> Degrade.frameFraction(s, level)
            MONOCHROME -> if (level > 0) Degrade.monochrome(s) else s
        }
    }
}

internal object Degrade {
    private fun copy(img: BufferedImage): BufferedImage = Cv.toImage(Cv.toMat(img))

    private fun bytes(img: BufferedImage): ByteArray = (img.raster.dataBuffer as DataBufferByte).data

    fun scale(s: Sample, f: Double): Sample {
        if (f >= 0.999) return s
        val m = Cv.scale(Cv.toMat(s.image), f)
        return Sample(Cv.toImage(m), s.plate.scaled(f))
    }

    fun gaussian(s: Sample, sigma: Double): Sample {
        if (sigma <= 0.05) return s
        val out = Mat()
        imgproc.GaussianBlur(Cv.toMat(s.image), out, Size(0, 0), sigma)
        return Sample(Cv.toImage(out), s.plate)
    }

    fun motion(s: Sample, length: Double): Sample {
        val n = length.roundToInt()
        if (n < 2) return s
        val kernel = Mat(1, n, core.CV_32F, Scalar(1.0 / n))
        val out = Mat()
        imgproc.filter2D(Cv.toMat(s.image), out, -1, kernel)
        return Sample(Cv.toImage(out), s.plate)
    }

    /** Applies [f] (B, G, R in 0..255 -> new value) to pixels inside the plate box where [mask] is true. */
    private inline fun editPlate(s: Sample, mask: (x: Int, y: Int) -> Boolean, f: (c: Int, v: Int, x: Int, y: Int) -> Int): Sample {
        val img = copy(s.image)
        val d = bytes(img)
        val b = s.plate.clippedTo(img.width, img.height)
        for (y in b.y.toInt() until min(img.height, b.y2.toInt() + 1)) for (x in b.x.toInt() until min(img.width, b.x2.toInt() + 1)) {
            if (!mask(x, y)) continue
            val i = (y * img.width + x) * 3
            for (c in 0..2) d[i + c] = f(c, d[i + c].toInt() and 0xFF, x, y).coerceIn(0, 255).toByte()
        }
        return Sample(img, s.plate)
    }

    fun contrast(s: Sample, factor: Double): Sample {
        if (factor >= 0.999) return s
        val img = s.image
        val d = bytes(Cv.ensureBgr(img))
        val b = s.plate.clippedTo(img.width, img.height)
        val mean = DoubleArray(3)
        var n = 0
        for (y in b.y.toInt() until b.y2.toInt()) for (x in b.x.toInt() until b.x2.toInt()) {
            val i = (y * img.width + x) * 3
            for (c in 0..2) mean[c] += d[i + c].toInt() and 0xFF
            n++
        }
        for (c in 0..2) mean[c] /= max(1, n)
        return editPlate(s, { _, _ -> true }) { c, v, _, _ -> (mean[c] + factor * (v - mean[c])).roundToInt() }
    }

    fun exposure(s: Sample, ev: Double, rnd: Random): Sample {
        if (ev == 0.0) return s
        val gain = 2.0.pow(ev)
        val lut = IntArray(256) { v ->
            val lin = (v / 255.0).let { if (it <= 0.04045) it / 12.92 else ((it + 0.055) / 1.055).pow(2.4) } * gain
            val srgb = if (lin <= 0.0031308) 12.92 * lin else 1.055 * min(1.0, lin).pow(1 / 2.4) - 0.055
            (srgb * 255).roundToInt().coerceIn(0, 255)
        }
        val img = copy(s.image)
        val d = bytes(img)
        val jr = java.util.Random(rnd.nextLong())
        for (i in d.indices) d[i] = (lut[d[i].toInt() and 0xFF] + jr.nextGaussian() * 2.0).roundToInt().coerceIn(0, 255).toByte()
        return Sample(img, s.plate)
    }

    fun glare(s: Sample, fraction: Double, rnd: Random): Sample {
        if (fraction <= 0) return s
        val p = s.plate
        // Ellipse with the plate's aspect; area = fraction * plate area (core), soft edge outside.
        val rx = sqrt(fraction * p.width * p.height / Math.PI * (p.width / p.height))
        val ry = rx * p.height / p.width
        val cx = p.x + p.width * rnd.nextDouble(0.3, 0.7)
        val cy = p.y + p.height * rnd.nextDouble(0.35, 0.65)
        return editPlate(s, { _, _ -> true }) { _, v, x, y ->
            val r = sqrt(((x - cx) / rx).pow(2) + ((y - cy) / ry).pow(2))
            val w = if (r <= 1.0) 1.0 else kotlin.math.exp(-((r - 1) / 0.15).pow(2))
            (v + w * (255 - v) + w * 40).roundToInt()
        }
    }

    fun occludeSide(s: Sample, fraction: Double, rnd: Random): Sample {
        if (fraction <= 0) return s
        val p = s.plate
        val fromLeft = rnd.nextBoolean()
        val edge = if (fromLeft) p.x + fraction * p.width else p.x2 - fraction * p.width
        val jr = java.util.Random(rnd.nextLong())
        val mud = intArrayOf(45, 65, 85) // BGR brown
        return editPlate(s, { x, _ -> if (fromLeft) x <= edge else x >= edge }) { c, _, _, _ -> mud[c] + (jr.nextGaussian() * 8).roundToInt() }
    }

    fun occludeSpots(s: Sample, fraction: Double, rnd: Random): Sample {
        if (fraction <= 0) return s
        val p = s.plate
        val snow = rnd.nextBoolean()
        val color = if (snow) intArrayOf(240, 240, 238) else intArrayOf(45, 65, 85)
        val spots = ArrayList<Triple<Double, Double, Double>>()
        // Add circular spots until the covered share of the plate box reaches the target.
        val w = p.width.roundToInt().coerceAtLeast(1)
        val h = p.height.roundToInt().coerceAtLeast(1)
        val covered = BooleanArray(w * h)
        var count = 0
        var guard = 0
        while (count < fraction * w * h && guard++ < 500) {
            val r = p.height * rnd.nextDouble(0.15, 0.4)
            val sx = rnd.nextDouble(0.0, w.toDouble())
            val sy = rnd.nextDouble(0.0, h.toDouble())
            spots += Triple(p.x + sx, p.y + sy, r)
            for (yy in max(0, (sy - r).toInt()) until min(h, (sy + r).toInt() + 1)) for (xx in max(0, (sx - r).toInt()) until min(w, (sx + r).toInt() + 1)) {
                if ((xx - sx).pow(2) + (yy - sy).pow(2) <= r * r && !covered[yy * w + xx]) {
                    covered[yy * w + xx] = true
                    count++
                }
            }
        }
        return editPlate(s, { x, y -> spots.any { (sx, sy, r) -> (x - sx).pow(2) + (y - sy).pow(2) <= r * r } }) { c, _, _, _ -> color[c] }
    }

    /**
     * Rotates the scene plane about the plate centre (yaw about the vertical axis, pitch about the horizontal,
     * roll in-plane) and re-projects it with a pinhole camera (focal length = 3 x image width, a moderate telephoto as on ANPR cameras).
     */
    fun perspective(s: Sample, yawDeg: Double, pitchDeg: Double, rollDeg: Double): Sample {
        if (yawDeg == 0.0 && pitchDeg == 0.0 && rollDeg == 0.0) return s
        val w = s.image.width
        val h = s.image.height
        val f = 3.0 * w
        val pcx = s.plate.centerX
        val pcy = s.plate.centerY
        val ay = Math.toRadians(yawDeg)
        val ap = Math.toRadians(pitchDeg)
        val ar = Math.toRadians(rollDeg)
        fun project(x: Double, y: Double): Pt {
            var px = x - pcx
            var py = y - pcy
            var pz = 0.0
            // roll (z axis)
            val rx = px * cos(ar) - py * sin(ar)
            val ry = px * sin(ar) + py * cos(ar)
            px = rx; py = ry
            // yaw (y axis)
            val yx = px * cos(ay) + pz * sin(ay)
            val yz = -px * sin(ay) + pz * cos(ay)
            px = yx; pz = yz
            // pitch (x axis)
            val qy = py * cos(ap) - pz * sin(ap)
            val qz = py * sin(ap) + pz * cos(ap)
            py = qy; pz = qz
            val depth = f + pz
            return Pt(f * px / depth + pcx, f * py / depth + pcy)
        }
        val srcPts = listOf(Pt(0.0, 0.0), Pt(w.toDouble(), 0.0), Pt(w.toDouble(), h.toDouble()), Pt(0.0, h.toDouble()))
        val dstPts = srcPts.map { project(it.x, it.y) }
        val src = Mat(4, 2, core.CV_32F)
        val dst = Mat(4, 2, core.CV_32F)
        val si = src.createIndexer<FloatIndexer>()
        val di = dst.createIndexer<FloatIndexer>()
        for (i in 0 until 4) {
            si.put(i.toLong(), 0L, srcPts[i].x.toFloat()); si.put(i.toLong(), 1L, srcPts[i].y.toFloat())
            di.put(i.toLong(), 0L, dstPts[i].x.toFloat()); di.put(i.toLong(), 1L, dstPts[i].y.toFloat())
        }
        si.release(); di.release()
        val m = imgproc.getPerspectiveTransform(src, dst)
        val out = Mat()
        imgproc.warpPerspective(Cv.toMat(s.image), out, m, Size(w, h), imgproc.INTER_LINEAR, core.BORDER_REPLICATE, Scalar())
        val p = s.plate
        val corners = listOf(Pt(p.x, p.y), Pt(p.x2, p.y), Pt(p.x2, p.y2), Pt(p.x, p.y2)).map { project(it.x, it.y) }
        return Sample(Cv.toImage(out), Box.bounding(corners).clippedTo(w, h))
    }

    fun noise(s: Sample, sigma: Double, rnd: Random): Sample {
        if (sigma <= 0) return s
        val img = copy(s.image)
        val d = bytes(img)
        val jr = java.util.Random(rnd.nextLong())
        for (i in d.indices) d[i] = ((d[i].toInt() and 0xFF) + jr.nextGaussian() * sigma).roundToInt().coerceIn(0, 255).toByte()
        return Sample(img, s.plate)
    }

    fun frameFraction(s: Sample, fraction: Double): Sample {
        val p = s.plate
        val cw = min(s.image.width.toDouble(), p.width / fraction)
        val ch = min(s.image.height.toDouble(), max(p.height * 1.15, cw * 0.75))
        val x = (p.centerX - cw / 2).coerceIn(0.0, s.image.width - cw)
        val y = (p.centerY - ch / 2).coerceIn(0.0, s.image.height - ch)
        val crop = s.image.getSubimage(x.toInt(), y.toInt(), cw.toInt(), ch.toInt())
        return Sample(Cv.ensureBgr(crop), p.translated(-x.toInt().toDouble(), -y.toInt().toDouble()))
    }

    fun monochrome(s: Sample): Sample {
        val g = Cv.gray(Cv.toMat(s.image))
        val bgr = Mat()
        imgproc.cvtColor(g, bgr, imgproc.COLOR_GRAY2BGR)
        return Sample(Cv.toImage(bgr), s.plate)
    }
}
