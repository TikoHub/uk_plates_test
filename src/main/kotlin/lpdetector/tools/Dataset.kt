package lpdetector.tools

import lpdetector.Box
import java.awt.image.BufferedImage
import java.nio.file.Files
import java.nio.file.Path
import javax.imageio.ImageIO
import kotlin.io.path.extension
import kotlin.io.path.isDirectory
import kotlin.io.path.isRegularFile
import kotlin.io.path.name
import kotlin.io.path.nameWithoutExtension

/** One labelled image. [plates] is null when no box annotation exists (image-level label only). */
data class LabeledImage(val path: Path, val positive: Boolean, val plates: List<Box>?)

/**
 * Dataset layouts:
 *  1. `<dir>/positive/` and `<dir>/negative/` (image-level labels). Optional YOLO box labels: a `.txt` with the
 *     same base name next to the image or in `<dir>/labels/`.
 *  2. YOLO: `<dir>/images/` + `<dir>/labels/`; an image with a missing or empty label file is a negative.
 */
object Dataset {
    private val imageExtensions = setOf("jpg", "jpeg", "png", "bmp", "gif")

    fun load(dir: Path): List<LabeledImage> {
        require(dir.isDirectory()) { "Not a directory: $dir" }
        val pos = dir.resolve("positive")
        val neg = dir.resolve("negative")
        if (pos.isDirectory() || neg.isDirectory()) {
            val labels = dir.resolve("labels")
            return listImages(pos).map { LabeledImage(it, true, readYoloLabels(it, labels)) } +
                listImages(neg).map { LabeledImage(it, false, emptyList()) }
        }
        val images = dir.resolve("images")
        require(images.isDirectory()) { "Expected positive/ + negative/ or images/ + labels/ under $dir" }
        val labels = dir.resolve("labels")
        return listImages(images).map { img ->
            val boxes = readYoloLabels(img, labels) ?: emptyList()
            LabeledImage(img, boxes.isNotEmpty(), boxes)
        }
    }

    fun listImages(dir: Path): List<Path> {
        if (!dir.isDirectory()) return emptyList()
        return Files.list(dir).use { s ->
            s.filter { it.isRegularFile() && it.extension.lowercase() in imageExtensions }.sorted().toList()
        }
    }

    fun readImage(path: Path): BufferedImage =
        ImageIO.read(path.toFile()) ?: throw IllegalArgumentException("Unsupported image format: $path")

    /** YOLO labels: `class cx cy w h` normalised to 0..1, one plate per line. Returns null if no label file. */
    fun readYoloLabels(image: Path, labelsDir: Path?): List<Box>? {
        val candidates = listOfNotNull(
            image.resolveSibling(image.nameWithoutExtension + ".txt"),
            labelsDir?.resolve(image.nameWithoutExtension + ".txt"),
        )
        val file = candidates.firstOrNull { it.isRegularFile() } ?: return null
        val (w, h) = imageSize(image)
        return Files.readAllLines(file).map { it.trim() }.filter { it.isNotEmpty() }.map { line ->
            val p = line.split(Regex("\\s+")).map { it.toDouble() }
            require(p.size >= 5) { "Bad YOLO label line in $file: $line" }
            Box((p[1] - p[3] / 2) * w, (p[2] - p[4] / 2) * h, p[3] * w, p[4] * h)
        }
    }

    fun writeYoloLabels(file: Path, boxes: List<Box>, imageWidth: Int, imageHeight: Int) {
        Files.write(file, boxes.map { b ->
            "0 %.6f %.6f %.6f %.6f".format(java.util.Locale.ROOT,
                b.centerX / imageWidth, b.centerY / imageHeight, b.width / imageWidth, b.height / imageHeight)
        })
    }

    private fun imageSize(path: Path): Pair<Int, Int> {
        ImageIO.createImageInputStream(path.toFile()).use { input ->
            val readers = ImageIO.getImageReaders(input)
            if (readers.hasNext()) {
                val r = readers.next()
                try {
                    r.input = input
                    return r.getWidth(0) to r.getHeight(0)
                } finally {
                    r.dispose()
                }
            }
        }
        val img = readImage(path)
        return img.width to img.height
    }
}

/** Minimal `--key value` / `--flag` argument parser for the command-line tools. */
class Args(argv: Array<String>) {
    private val values = HashMap<String, String>()
    val positional = ArrayList<String>()

    init {
        var i = 0
        while (i < argv.size) {
            val a = argv[i]
            if (a.startsWith("--")) {
                val key = a.removePrefix("--")
                if (key.contains('=')) {
                    values[key.substringBefore('=')] = key.substringAfter('=')
                } else if (i + 1 < argv.size && !argv[i + 1].startsWith("--")) {
                    values[key] = argv[++i]
                } else {
                    values[key] = "true"
                }
            } else positional += a
            i++
        }
    }

    fun string(key: String): String? = values[key]
    fun string(key: String, default: String): String = values[key] ?: default
    fun int(key: String, default: Int): Int = values[key]?.toInt() ?: default
    fun double(key: String): Double? = values[key]?.toDouble()
    fun flag(key: String): Boolean = values[key] == "true"
    fun path(key: String): Path? = values[key]?.let { Path.of(it) }
}

internal fun Path.displayName(): String = name
