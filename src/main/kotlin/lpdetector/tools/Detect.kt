package lpdetector.tools

import lpdetector.DetectionResult
import lpdetector.DetectorConfig
import lpdetector.LicensePlateDetector
import java.awt.BasicStroke
import java.awt.Color
import java.awt.Font
import java.awt.geom.Path2D
import java.awt.image.BufferedImage
import java.nio.file.Files
import java.nio.file.Path
import javax.imageio.ImageIO

/**
 * Runs the detector on images (files or directories) and prints verdict, confidence, boxes and conditions.
 *
 *   gradlew detect --args="photo.jpg other_dir --debug-dir build/debug [--config lpd.properties]"
 */
fun main(argv: Array<String>) {
    val args = Args(argv)
    val config = DetectorConfig.load(args.path("config"))
    val debugDir = args.path("debug-dir")?.also { Files.createDirectories(it) }
    val files = args.positional.flatMap { p ->
        val path = Path.of(p)
        if (Files.isDirectory(path)) Dataset.listImages(path) else listOf(path)
    }
    require(files.isNotEmpty()) { "Usage: detect <image|dir>... [--debug-dir dir] [--config file]" }
    LicensePlateDetector(config).use { detector ->
        println("backend=${detector.backendKind} threshold=${detector.threshold}")
        for (f in files) {
            val image = Dataset.readImage(f)
            val r = detector.detect(image)
            println(describe(f.displayName(), r))
            if (debugDir != null) ImageIO.write(drawDebug(image, r), "png", debugDir.resolve(f.fileName.toString().substringBeforeLast('.') + "_debug.png").toFile())
        }
    }
}

fun describe(name: String, r: DetectionResult): String = buildString {
    append("%s: %s conf=%.3f (%d ms, min plate width %.0f px)".format(name, r.verdict, r.confidence, r.elapsedMs, r.guaranteedMinPlateWidthPx))
    if (r.issues.isNotEmpty()) append("\n  issues: ").append(r.issues.joinToString("; "))
    val q = r.quality
    append("\n  image: %dx%d meanY=%.0f sat=%.3f blur=%s px (max %.2f) noise=%.1f gray=%s".format(
        q.width, q.height, q.meanLuma, q.saturatedFraction, q.blurSigmaPx?.let { "%.2f".format(it) }, q.maxBlurSigmaPx, q.noiseSigma, q.grayscale))
    for (c in r.candidates.take(5)) {
        val m = c.metrics
        append("\n  %.3f (raw %.3f) %s chars=%d w=%.0fpx charH=%.1fpx C=%.2f dL=%.0f blur/stroke=%s glare=%.2f roll=%s yaw=%s pitch=%s".format(
            c.confidence, c.backendScore, c.box, m.visibleChars, m.widthPx, m.charHeightPx, m.michelsonContrast, m.lumaDelta,
            m.blurToStroke?.let { "%.2f".format(it) }, m.glareFraction,
            m.rollDeg?.let { "%.0f".format(it) }, m.yawDeg?.let { "%.0f".format(it) }, m.pitchDeg?.let { "%.0f".format(it) }))
        if (c.violations.isNotEmpty()) append("\n      outside conditions: ").append(c.violations.joinToString("; "))
    }
}

fun drawDebug(image: BufferedImage, r: DetectionResult): BufferedImage {
    val out = BufferedImage(image.width, image.height, BufferedImage.TYPE_INT_RGB)
    val g = out.createGraphics()
    g.drawImage(image, 0, 0, null)
    g.font = Font(Font.SANS_SERIF, Font.BOLD, 14)
    for (c in r.candidates) {
        g.color = if (c.confidence >= r.threshold) Color.GREEN else Color.ORANGE
        g.stroke = BasicStroke(2f)
        g.drawRect(c.box.x.toInt(), c.box.y.toInt(), c.box.width.toInt(), c.box.height.toInt())
        c.corners?.let { pts ->
            val p = Path2D.Double()
            p.moveTo(pts[0].x, pts[0].y)
            pts.drop(1).forEach { p.lineTo(it.x, it.y) }
            p.closePath()
            g.color = Color.CYAN
            g.stroke = BasicStroke(1f)
            g.draw(p)
        }
        g.color = Color.YELLOW
        g.drawString("%.2f".format(c.confidence), c.box.x.toInt(), (c.box.y - 3).toInt().coerceAtLeast(12))
    }
    g.color = Color.WHITE
    g.drawString("${r.verdict} %.2f".format(r.confidence), 5, 16)
    g.dispose()
    return out
}
