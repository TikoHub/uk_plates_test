package lpdetector

import lpdetector.synth.SceneGenerator
import lpdetector.synth.SyntheticSample
import java.awt.Color
import java.awt.image.BufferedImage
import java.nio.file.Files
import kotlin.random.Random

/** Deterministic synthetic test data and detector factories shared by the tests. */
object Fixtures {
    fun positive(seed: Int, plateWidth: IntRange = 120..220): SyntheticSample =
        SceneGenerator.positive(Random(seed), plateWidth = plateWidth)

    fun negative(seed: Int): SyntheticSample = SceneGenerator.negative(Random(seed))

    fun solid(width: Int, height: Int, color: Color): BufferedImage {
        val img = BufferedImage(width, height, BufferedImage.TYPE_3BYTE_BGR)
        val g = img.createGraphics()
        g.color = color
        g.fillRect(0, 0, width, height)
        g.dispose()
        return img
    }

    val defaultConfig = DetectorConfig()

    val modelAvailable: Boolean get() = Files.isRegularFile(defaultConfig.modelPath)

    fun classical(config: DetectorConfig = defaultConfig.copy(backend = BackendKind.CLASSICAL)) = LicensePlateDetector(config)

    fun onnx(config: DetectorConfig = defaultConfig.copy(backend = BackendKind.ONNX)) = LicensePlateDetector(config)
}
