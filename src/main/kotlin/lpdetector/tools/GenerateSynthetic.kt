package lpdetector.tools

import lpdetector.synth.SceneGenerator
import java.nio.file.Files
import java.nio.file.Path
import javax.imageio.ImageIO
import kotlin.random.Random

/**
 * Writes a synthetic dataset in the `positive/` + `negative/` layout with YOLO box labels next to positives.
 *
 *   gradlew generateSynthetic --args="--out data/synthetic --positives 200 --negatives 200 --seed 1"
 */
fun main(argv: Array<String>) {
    val args = Args(argv)
    val out = args.path("out") ?: Path.of("data", "synthetic")
    val nPos = args.int("positives", 200)
    val nNeg = args.int("negatives", 200)
    val seed = args.int("seed", 1)
    val width = args.int("width", 640)
    val height = args.int("height", 480)
    generateSynthetic(out, nPos, nNeg, seed, width, height)
    println("Wrote $nPos positives and $nNeg negatives to ${out.toAbsolutePath()}")
}

fun generateSynthetic(out: Path, positives: Int, negatives: Int, seed: Int, width: Int = 640, height: Int = 480) {
    val posDir = Files.createDirectories(out.resolve("positive"))
    val negDir = Files.createDirectories(out.resolve("negative"))
    for (i in 0 until positives) {
        val s = SceneGenerator.positive(Random(seed * 100_003L + i), width, height)
        val file = posDir.resolve("pos_%05d.png".format(i))
        ImageIO.write(s.image, "png", file.toFile())
        Dataset.writeYoloLabels(posDir.resolve("pos_%05d.txt".format(i)), s.plates, width, height)
    }
    for (i in 0 until negatives) {
        val s = SceneGenerator.negative(Random(seed * 200_003L + i), width, height)
        ImageIO.write(s.image, "png", negDir.resolve("neg_%05d.png".format(i)).toFile())
    }
}
