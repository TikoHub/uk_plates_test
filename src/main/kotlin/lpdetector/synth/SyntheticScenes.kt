package lpdetector.synth

import lpdetector.Box
import lpdetector.Pt
import lpdetector.UkPlate
import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.GradientPaint
import java.awt.Graphics2D
import java.awt.RenderingHints
import java.awt.geom.AffineTransform
import java.awt.geom.Ellipse2D
import java.awt.geom.Point2D
import java.awt.geom.Rectangle2D
import java.awt.geom.RoundRectangle2D
import java.awt.image.BufferedImage
import java.awt.image.DataBufferByte
import kotlin.math.roundToInt
import kotlin.random.Random

/** A synthetic image with ground-truth plate boxes (empty for negatives). */
data class SyntheticSample(val image: BufferedImage, val plates: List<Box>)

/**
 * Renders UK plates with BS AU 145e proportions (character cells 50x79 mm, 11 mm gaps, 33 mm group gap).
 * The mandatory Charles Wright font is not freely available; the JVM's bold sans-serif is stretched into the
 * standard character cells instead, which gives the right size, stroke weight and spacing.
 */
object UkPlateRenderer {
    private const val LETTERS = "ABCDEFGHJKLMNOPRSTUVWXY"
    private val font = Font(Font.SANS_SERIF, Font.BOLD, 200)

    fun randomRegistration(rnd: Random): String {
        fun l() = LETTERS[rnd.nextInt(LETTERS.length)]
        fun d() = '0' + rnd.nextInt(10)
        return "${l()}${l()}${d()}${d()} ${l()}${l()}${l()}"
    }

    /**
     * @param rear yellow background (rear plate) instead of white (front plate)
     * @param band left-hand national identifier band (UK flag area / green zero-emission flash)
     */
    fun render(registration: String, widthPx: Int, rear: Boolean, rnd: Random, band: Boolean = false, border: Boolean = false): BufferedImage {
        val k = widthPx / UkPlate.WIDTH_MM
        val heightPx = (UkPlate.HEIGHT_MM * k).roundToInt()
        val img = BufferedImage(widthPx, heightPx, BufferedImage.TYPE_INT_RGB)
        val g = img.createGraphics()
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
        g.color = if (rear) Color(245 + rnd.nextInt(10), 196 + rnd.nextInt(20), 10 + rnd.nextInt(30))
        else Color(238 + rnd.nextInt(17), 238 + rnd.nextInt(17), 236 + rnd.nextInt(19))
        g.fillRect(0, 0, widthPx, heightPx)
        if (border) {
            g.color = Color(15, 15, 15)
            g.stroke = BasicStroke((2.5 * k).toFloat())
            g.draw(Rectangle2D.Double(3 * k, 3 * k, widthPx - 6 * k, heightPx - 6 * k))
        }
        var xMm = if (band) UkPlate.WIDTH_MM - UkPlate.MARGIN_MM - UkPlate.ROW_LENGTH_MM else (UkPlate.WIDTH_MM - UkPlate.ROW_LENGTH_MM) / 2
        if (band) {
            g.color = if (rnd.nextBoolean()) Color(0, 51, 153) else Color(0, 150, 64)
            g.fill(Rectangle2D.Double(4 * k, 4 * k, 40 * k, heightPx - 8 * k))
            g.color = Color.WHITE
            g.font = Font(Font.SANS_SERIF, Font.BOLD, (22 * k).roundToInt().coerceAtLeast(1))
            g.drawString("UK", (8 * k).toFloat(), (heightPx - 12 * k).toFloat())
        }
        g.color = Color(15 + rnd.nextInt(15), 15 + rnd.nextInt(15), 15 + rnd.nextInt(15))
        val y0 = (UkPlate.HEIGHT_MM - UkPlate.CHAR_HEIGHT_MM) / 2 * k
        for (ch in registration) {
            if (ch == ' ') {
                xMm += UkPlate.GROUP_GAP_MM - UkPlate.CHAR_GAP_MM
                continue
            }
            drawGlyph(g, ch, xMm * k, y0, UkPlate.CHAR_WIDTH_MM * k, UkPlate.CHAR_HEIGHT_MM * k)
            xMm += UkPlate.CHAR_WIDTH_MM + UkPlate.CHAR_GAP_MM
        }
        g.dispose()
        return img
    }

    private fun drawGlyph(g: Graphics2D, ch: Char, x: Double, y: Double, cellW: Double, cellH: Double) {
        val outline = font.createGlyphVector(g.fontRenderContext, ch.toString()).outline
        val b = outline.bounds2D
        val sy = cellH / b.height
        val natural = b.width * sy
        val targetW = if (natural < cellW * 0.8) natural else cellW // keep narrow glyphs ("1") narrow
        val at = AffineTransform()
        at.translate(x + (cellW - targetW) / 2, y)
        at.scale(targetW / b.width, sy)
        at.translate(-b.x, -b.y)
        g.fill(at.createTransformedShape(outline))
    }
}

/** Street-like scenes with a car carrying a UK plate (positives) or without one (negatives). */
object SceneGenerator {
    private val carColors = listOf(
        Color(235, 235, 235), Color(180, 182, 186), Color(35, 35, 38), Color(150, 22, 25),
        Color(25, 45, 120), Color(95, 98, 102), Color(30, 70, 45), Color(200, 170, 120),
    )

    fun positive(rnd: Random, width: Int = 640, height: Int = 480, plateWidth: IntRange = 110..220): SyntheticSample {
        val img = background(rnd, width, height)
        val g = graphics(img)
        val pw = rnd.nextInt(plateWidth.first, plateWidth.last + 1)
        val car = drawCar(g, rnd, width, height, pw)
        val plate = UkPlateRenderer.render(
            UkPlateRenderer.randomRegistration(rnd), pw, rear = rnd.nextBoolean(), rnd = rnd,
            band = rnd.nextDouble() < 0.3, border = rnd.nextDouble() < 0.25,
        )
        val cx = car.centerX
        val cy = car.y + car.height * 0.68
        val roll = Math.toRadians(rnd.nextDouble(-2.0, 2.0))
        val at = AffineTransform()
        at.translate(cx, cy)
        at.rotate(roll)
        at.translate(-plate.width / 2.0, -plate.height / 2.0)
        if (rnd.nextDouble() < 0.5) {
            // Plate recess / holder around the plate.
            val old = g.transform
            g.transform(at)
            g.color = Color(20 + rnd.nextInt(25), 20 + rnd.nextInt(25), 20 + rnd.nextInt(25))
            val m = plate.height * 0.12
            g.fill(RoundRectangle2D.Double(-m, -m, plate.width + 2 * m, plate.height + 2 * m, m, m))
            g.transform = old
        }
        g.drawImage(plate, at, null)
        shade(g, rnd, width, height)
        g.dispose()
        val corners = listOf(Pt(0.0, 0.0), Pt(plate.width.toDouble(), 0.0), Pt(plate.width.toDouble(), plate.height.toDouble()), Pt(0.0, plate.height.toDouble()))
            .map { val p = at.transform(Point2D.Double(it.x, it.y), null); Pt(p.x, p.y) }
        return SyntheticSample(finish(img, rnd), listOf(Box.bounding(corners).clippedTo(width, height)))
    }

    /** Uneven lighting: a soft translucent gradient across the scene. */
    private fun shade(g: Graphics2D, rnd: Random, w: Int, h: Int) {
        val dark = Color(0, 0, 0, rnd.nextInt(0, 70))
        val clear = Color(0, 0, 0, 0)
        val horizontal = rnd.nextBoolean()
        g.paint = if (horizontal) GradientPaint(0f, 0f, dark, w.toFloat(), 0f, clear) else GradientPaint(0f, 0f, clear, 0f, h.toFloat(), dark)
        g.fillRect(0, 0, w, h)
        g.paint = null
    }

    /** Camera-like finish: slight optical blur and sensor noise. */
    private fun finish(img: BufferedImage, rnd: Random): BufferedImage {
        val sigma = rnd.nextDouble(0.5, 0.9)
        val k = FloatArray(9)
        var sum = 0f
        for (y in -1..1) for (x in -1..1) {
            val v = kotlin.math.exp(-(x * x + y * y) / (2 * sigma * sigma)).toFloat()
            k[(y + 1) * 3 + x + 1] = v
            sum += v
        }
        for (i in k.indices) k[i] /= sum
        val blurred = BufferedImage(img.width, img.height, BufferedImage.TYPE_3BYTE_BGR)
        java.awt.image.ConvolveOp(java.awt.image.Kernel(3, 3, k), java.awt.image.ConvolveOp.EDGE_NO_OP, null).filter(img, blurred)
        addNoise(blurred, rnd, rnd.nextDouble(1.0, 4.0))
        return blurred
    }

    fun negative(rnd: Random, width: Int = 640, height: Int = 480): SyntheticSample {
        val img = background(rnd, width, height)
        val g = graphics(img)
        when (rnd.nextInt(6)) {
            0 -> drawCar(g, rnd, width, height, rnd.nextInt(110, 220))                       // car, no plate
            1 -> drawCar(g, rnd, width, height, rnd.nextInt(110, 220)).let { emptyHolder(g, rnd, it) }
            2 -> drawCar(g, rnd, width, height, rnd.nextInt(110, 220)).let { blankPlate(g, rnd, it) }
            3 -> textSign(g, rnd, width, height)
            4 -> grille(g, rnd, width, height)
            else -> {}                                                                       // clutter only
        }
        shade(g, rnd, width, height)
        g.dispose()
        return SyntheticSample(finish(img, rnd), emptyList())
    }

    private fun graphics(img: BufferedImage): Graphics2D = img.createGraphics().apply {
        setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON)
        setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR)
    }

    private fun randomColor(rnd: Random, alpha: Int = 255) = Color(rnd.nextInt(256), rnd.nextInt(256), rnd.nextInt(256), alpha)

    private fun background(rnd: Random, w: Int, h: Int): BufferedImage {
        val img = BufferedImage(w, h, BufferedImage.TYPE_3BYTE_BGR)
        val g = graphics(img)
        val horizon = (h * rnd.nextDouble(0.3, 0.55)).toInt()
        val sky = Color(110 + rnd.nextInt(100), 140 + rnd.nextInt(90), 170 + rnd.nextInt(80))
        g.paint = GradientPaint(0f, 0f, sky, 0f, horizon.toFloat(), sky.brighter())
        g.fillRect(0, 0, w, horizon)
        val road = 70 + rnd.nextInt(70)
        g.paint = GradientPaint(0f, horizon.toFloat(), Color(road, road, road + 5), 0f, h.toFloat(), Color(road / 2, road / 2, road / 2))
        g.fillRect(0, horizon, w, h - horizon)
        repeat(rnd.nextInt(15, 35)) {
            g.color = randomColor(rnd, 150 + rnd.nextInt(106))
            val x = rnd.nextInt(-50, w)
            val y = rnd.nextInt(-50, h)
            val sw = rnd.nextInt(8, 160)
            val sh = rnd.nextInt(8, 160)
            when (rnd.nextInt(3)) {
                0 -> g.fillRect(x, y, sw, sh)
                1 -> g.fill(Ellipse2D.Double(x.toDouble(), y.toDouble(), sw.toDouble(), sh.toDouble()))
                else -> {
                    g.stroke = BasicStroke(rnd.nextInt(1, 6).toFloat())
                    g.drawLine(x, y, x + sw, y + sh)
                }
            }
        }
        // Small scene text (shop signs, stickers) far below plate size.
        repeat(rnd.nextInt(0, 4)) {
            g.color = randomColor(rnd)
            g.font = Font(Font.SANS_SERIF, Font.PLAIN, rnd.nextInt(8, 14))
            g.drawString(randomWord(rnd, rnd.nextInt(3, 10)), rnd.nextInt(0, w - 40), rnd.nextInt(10, h))
        }
        g.dispose()
        return img
    }

    /** Draws a car rear/front and returns its body box; the plate goes at 68% of the body height. */
    private fun drawCar(g: Graphics2D, rnd: Random, w: Int, h: Int, plateWidth: Int): Box {
        val bw = plateWidth * rnd.nextDouble(3.3, 4.3)
        val bh = bw * rnd.nextDouble(0.5, 0.68)
        val plateH = plateWidth / UkPlate.ASPECT
        val cx = rnd.nextDouble(plateWidth * 0.75, w - plateWidth * 0.75)
        // Prefer the whole body (and wheels) in frame; otherwise just keep the plate (at 68% of body height) inside.
        val wheelH = bh * 0.18
        val (minY, maxY) = if (bh + wheelH < h * 0.95) 2.0 to h - bh - wheelH - 2
        else plateH - bh * 0.68 to h - plateH - bh * 0.68
        val y = rnd.nextDouble(minY, maxOf(minY + 1, maxY))
        val x = cx - bw / 2
        g.color = Color(15, 15, 15)
        g.fill(RoundRectangle2D.Double(x + bw * 0.06, y + bh * 0.8, bw * 0.16, bh * 0.2 + wheelH, 10.0, 10.0))
        g.fill(RoundRectangle2D.Double(x + bw * 0.78, y + bh * 0.8, bw * 0.16, bh * 0.2 + wheelH, 10.0, 10.0))
        val color = carColors[rnd.nextInt(carColors.size)]
        g.paint = GradientPaint(0f, y.toFloat(), color.brighter(), 0f, (y + bh).toFloat(), color.darker())
        g.fill(RoundRectangle2D.Double(x, y, bw, bh, bw * 0.15, bw * 0.15))
        g.paint = null
        g.color = Color(30 + rnd.nextInt(30), 35 + rnd.nextInt(30), 45 + rnd.nextInt(30))
        g.fill(RoundRectangle2D.Double(x + bw * 0.12, y + bh * 0.05, bw * 0.76, bh * 0.3, bw * 0.05, bw * 0.05))
        val lamp = if (rnd.nextBoolean()) Color(190, 25, 25) else Color(230, 230, 210)
        g.color = lamp
        g.fill(RoundRectangle2D.Double(x + bw * 0.03, y + bh * 0.42, bw * 0.17, bh * 0.14, 8.0, 8.0))
        g.fill(RoundRectangle2D.Double(x + bw * 0.80, y + bh * 0.42, bw * 0.17, bh * 0.14, 8.0, 8.0))
        g.color = Color(25, 25, 25)
        g.fill(Rectangle2D.Double(x + bw * 0.02, y + bh * 0.84, bw * 0.96, bh * 0.12))
        return Box(x, y, bw, bh)
    }

    private fun emptyHolder(g: Graphics2D, rnd: Random, car: Box) {
        val pw = car.width / rnd.nextDouble(3.3, 4.3)
        val ph = pw / UkPlate.ASPECT
        g.color = Color(20 + rnd.nextInt(40), 20 + rnd.nextInt(40), 20 + rnd.nextInt(40))
        g.fill(Rectangle2D.Double(car.centerX - pw / 2, car.y + car.height * 0.68 - ph / 2, pw, ph))
    }

    private fun blankPlate(g: Graphics2D, rnd: Random, car: Box) {
        val pw = car.width / rnd.nextDouble(3.3, 4.3)
        val ph = pw / UkPlate.ASPECT
        g.color = if (rnd.nextBoolean()) Color(250, 205, 20) else Color(245, 245, 242)
        g.fill(Rectangle2D.Double(car.centerX - pw / 2, car.y + car.height * 0.68 - ph / 2, pw, ph))
    }

    /** A sign with several lines of dark text: text, but not a plate. */
    private fun textSign(g: Graphics2D, rnd: Random, w: Int, h: Int) {
        val sw = rnd.nextInt(180, 360)
        val lines = rnd.nextInt(3, 6)
        val fontPx = rnd.nextInt(16, 28)
        val sh = lines * (fontPx + 8) + 16
        val x = rnd.nextInt(0, w - sw)
        val y = rnd.nextInt(0, maxOf(1, h - sh))
        g.color = Color(240, 240, 235)
        g.fillRect(x, y, sw, sh)
        g.color = Color(20, 20, 20)
        g.font = Font(Font.SANS_SERIF, if (rnd.nextBoolean()) Font.BOLD else Font.PLAIN, fontPx)
        for (i in 0 until lines) g.drawString(randomWord(rnd, rnd.nextInt(8, 16)), x + 8, y + 8 + (i + 1) * (fontPx + 8) - 6)
    }

    /** A radiator grille / fence: a row of equal dark bars, i.e. a regular "character-like" pattern. */
    private fun grille(g: Graphics2D, rnd: Random, w: Int, h: Int) {
        val gw = rnd.nextInt(160, 360)
        val gh = (gw / rnd.nextDouble(3.0, 6.0)).toInt()
        val x = rnd.nextInt(0, w - gw)
        val y = rnd.nextInt(0, h - gh)
        g.color = Color(200, 200, 200)
        g.fillRect(x, y, gw, gh)
        g.color = Color(30, 30, 30)
        val bars = rnd.nextInt(6, 14)
        val step = gw.toDouble() / bars
        for (i in 0 until bars) g.fill(Rectangle2D.Double(x + i * step + step * 0.25, y + gh * 0.15, step * 0.5, gh * 0.7))
    }

    private fun randomWord(rnd: Random, n: Int) = String(CharArray(n) { if (rnd.nextDouble() < 0.15) ' ' else 'A' + rnd.nextInt(26) })

    fun addNoise(img: BufferedImage, rnd: Random, sigma: Double) {
        val data = (img.raster.dataBuffer as DataBufferByte).data
        val jr = java.util.Random(rnd.nextLong())
        for (i in data.indices) {
            val v = (data[i].toInt() and 0xFF) + jr.nextGaussian() * sigma
            data[i] = v.roundToInt().coerceIn(0, 255).toByte()
        }
    }
}
