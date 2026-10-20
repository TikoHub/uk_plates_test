package lpdetector

import java.nio.file.Files
import java.nio.file.Path
import java.util.Properties

enum class BackendKind { ONNX, CLASSICAL }

/** What [LicensePlateDetector.containsLicensePlate] does when the verdict is IMAGE_UNSUITABLE. */
enum class UnsuitablePolicy {
    /** Throw [UnsuitableImageException] (default: never guess). */
    THROW,

    /** Return false. */
    RETURN_FALSE,

    /** Ignore the quality gate and compare the best confidence with the threshold. */
    BEST_GUESS,
}

/** Layout of the ONNX model output. AUTO infers it from the output shape. */
enum class OutputFormat {
    AUTO,

    /** [N, 7] or [1, N, 7]: batch, x1, y1, x2, y2, class, score (open-image-models "end2end", NMS inside). */
    END2END,

    /** [1, N, 6]: x1, y1, x2, y2, score, class (Ultralytics export with nms=True). */
    XYXY_SCORE_CLASS,

    /** [1, 4 + classes, anchors] or [1, anchors, 4 + classes]: cx, cy, w, h, class scores (raw YOLOv8/11; NMS here). */
    RAW_YOLO,
}

/**
 * Limits of the operating envelope (see OPERATING_CONDITIONS.md). Defaults differ per backend and were
 * measured with `gradlew sweep`; re-measure on your own data before relying on them.
 */
data class OperatingLimits(
    /** Hard limit: shorter image side, px. */
    val minImageSide: Int,
    /** Minimum plate width in source-image pixels. */
    val minPlateWidthPx: Double,
    /** Minimum plate width in detector-input pixels; turns into a larger source-pixel minimum on big images. */
    val minPlateDetectorWidthPx: Double,
    /** Minimum measured character height, px (shrinks with pitch even when the plate is wide enough). */
    val minCharHeightPx: Double,
    /** Maximum plate width / image width. */
    val maxFrameFraction: Double,
    val minMichelsonContrast: Double,
    val minLumaDelta: Double,
    /** Minimum P90 luminance of the plate box (background brightness). */
    val minPlateBackgroundLuma: Double,
    /** Maximum edge-blur sigma as a fraction of the stroke width (plate level). */
    val maxBlurToStroke: Double,
    val maxGlareFraction: Double,
    val minVisibleChars: Int,
    val maxRollDeg: Double,
    val maxYawDeg: Double,
    val maxPitchDeg: Double,
    val minMeanLuma: Double,
    val maxMeanLuma: Double,
    val maxSaturatedFraction: Double,
    /** Maximum global edge-blur sigma as a multiple of the stroke of a minimum-width plate. */
    val maxGlobalBlurToStroke: Double,
    /** Maximum sensor-noise sigma, grey levels (Immerkaer estimate). */
    val maxNoiseSigma: Double,
) {
    companion object {
        fun defaultsFor(kind: BackendKind): OperatingLimits = when (kind) {
            // Calibrated on real photos (Open Images V7 validation, multi-country plates): 11000 joint samples of
            // 300 plates (scripts/calibrate_limits.py, target recall 0.97), validated on the other 330 plates.
            // Limits the joint data did not constrain (luma delta, background, glare, pitch, global blur, noise,
            // saturation, mean luma, frame fraction) are set where they still cover 95 % of the inside samples, so
            // the guarantee is not extrapolated beyond the data. Yaw is 35, not the calibrated 40: the yaw estimate
            // assumes UK character pitch and reads ~18 deg high on the mostly non-UK calibration plates, so for UK
            // plates 40 would extend past the yaw actually tested.
            BackendKind.ONNX -> OperatingLimits(
                minImageSide = 64,
                minPlateWidthPx = 48.0,
                minPlateDetectorWidthPx = 48.0,
                minCharHeightPx = 8.0,
                maxFrameFraction = 0.40,
                minMichelsonContrast = 0.10,
                minLumaDelta = 50.0,
                minPlateBackgroundLuma = 60.0,
                maxBlurToStroke = 0.70,
                maxGlareFraction = 0.40,
                minVisibleChars = 5,
                maxRollDeg = 12.5,
                maxYawDeg = 35.0,
                maxPitchDeg = 45.0,
                minMeanLuma = 35.0,
                maxMeanLuma = 180.0,
                maxSaturatedFraction = 0.30,
                maxGlobalBlurToStroke = 1.6,
                maxNoiseSigma = 4.0,
            )
            // Calibrated on 3000 joint synthetic samples (scripts/calibrate_limits.py), tightened where the
            // one-factor sweeps show a drop the joint data did not constrain (glare, frame fraction, roll, contrast).
            BackendKind.CLASSICAL -> OperatingLimits(
                minImageSide = 64,
                minPlateWidthPx = 64.0,
                minPlateDetectorWidthPx = 64.0,
                minCharHeightPx = 10.0,
                maxFrameFraction = 0.80,
                minMichelsonContrast = 0.30,
                minLumaDelta = 60.0,
                minPlateBackgroundLuma = 100.0,
                maxBlurToStroke = 0.65,
                maxGlareFraction = 0.10,
                minVisibleChars = 5,
                maxRollDeg = 15.0,
                maxYawDeg = 35.0,
                maxPitchDeg = 45.0,
                minMeanLuma = 35.0,
                maxMeanLuma = 200.0,
                maxSaturatedFraction = 0.50,
                maxGlobalBlurToStroke = 1.3,
                maxNoiseSigma = 8.0,
            )
        }
    }
}

/**
 * Detector configuration. Load from a properties file with [load]; every key can also be overridden by a
 * JVM system property with the same name prefixed by `lpd.` (e.g. `-Dlpd.threshold=0.6`).
 */
data class DetectorConfig(
    /** null = ONNX if the model file exists, otherwise the classical backend. */
    val backend: BackendKind? = null,
    val modelPath: Path = Path.of("models", "yolo-v9-s-608-license-plates-end2end.onnx"),
    /** Model input size when the model has dynamic input dimensions. */
    val modelInputSize: Int = 640,
    val outputFormat: OutputFormat = OutputFormat.AUTO,
    /** ONNX Runtime intra-op threads; 0 = runtime default. */
    val onnxThreads: Int = 0,
    /** Decision threshold for PLATE_PRESENT; null = per-backend default ([defaultThreshold]). */
    val threshold: Double? = null,
    /** ONNX only: scale the model score by segmented-character evidence (see [LicensePlateDetector]). */
    val charVerification: Boolean = true,
    /** Candidates below this score are discarded entirely. */
    val candidateMinScore: Double = 0.10,
    /** A below-threshold candidate at or above this score that violates the conditions makes the image IMAGE_UNSUITABLE. */
    val suspectMinScore: Double = 0.25,
    /** Disable to always answer PLATE_PRESENT / NO_PLATE. */
    val qualityGate: Boolean = true,
    val unsuitablePolicy: UnsuitablePolicy = UnsuitablePolicy.THROW,
    /** Allowed axis-aligned box aspect (width / height); excludes square plates and implausible boxes. */
    val minBoxAspect: Double = 1.5,
    val maxBoxAspect: Double = 10.0,
    /** The classical backend downsizes images to this longer side. */
    val classicalMaxSide: Int = 1280,
    /** Per-limit overrides from the properties file, applied on top of [OperatingLimits.defaultsFor]. */
    val limitOverrides: Map<String, String> = emptyMap(),
) {
    fun resolveBackend(): BackendKind = backend ?: if (Files.isRegularFile(modelPath)) BackendKind.ONNX else BackendKind.CLASSICAL

    fun defaultThreshold(kind: BackendKind): Double = when (kind) {
        // Highest threshold at which real plates inside the operating conditions are still found at >= 0.97
        // (Open Images V7: 0.977 at 0.45, 0.969 at 0.50); below 0.40 character-less boxes start to pass.
        BackendKind.ONNX -> 0.45
        BackendKind.CLASSICAL -> 0.50
    }

    fun thresholdFor(kind: BackendKind): Double = threshold ?: defaultThreshold(kind)

    fun limitsFor(kind: BackendKind): OperatingLimits {
        val d = OperatingLimits.defaultsFor(kind)
        val o = limitOverrides
        fun dbl(key: String, def: Double) = o[key]?.trim()?.toDouble() ?: def
        fun int(key: String, def: Int) = o[key]?.trim()?.toInt() ?: def
        return OperatingLimits(
            minImageSide = int("minImageSide", d.minImageSide),
            minPlateWidthPx = dbl("minPlateWidthPx", d.minPlateWidthPx),
            minPlateDetectorWidthPx = dbl("minPlateDetectorWidthPx", d.minPlateDetectorWidthPx),
            minCharHeightPx = dbl("minCharHeightPx", d.minCharHeightPx),
            maxFrameFraction = dbl("maxFrameFraction", d.maxFrameFraction),
            minMichelsonContrast = dbl("minMichelsonContrast", d.minMichelsonContrast),
            minLumaDelta = dbl("minLumaDelta", d.minLumaDelta),
            minPlateBackgroundLuma = dbl("minPlateBackgroundLuma", d.minPlateBackgroundLuma),
            maxBlurToStroke = dbl("maxBlurToStroke", d.maxBlurToStroke),
            maxGlareFraction = dbl("maxGlareFraction", d.maxGlareFraction),
            minVisibleChars = int("minVisibleChars", d.minVisibleChars),
            maxRollDeg = dbl("maxRollDeg", d.maxRollDeg),
            maxYawDeg = dbl("maxYawDeg", d.maxYawDeg),
            maxPitchDeg = dbl("maxPitchDeg", d.maxPitchDeg),
            minMeanLuma = dbl("minMeanLuma", d.minMeanLuma),
            maxMeanLuma = dbl("maxMeanLuma", d.maxMeanLuma),
            maxSaturatedFraction = dbl("maxSaturatedFraction", d.maxSaturatedFraction),
            maxGlobalBlurToStroke = dbl("maxGlobalBlurToStroke", d.maxGlobalBlurToStroke),
            maxNoiseSigma = dbl("maxNoiseSigma", d.maxNoiseSigma),
        )
    }

    companion object {
        const val DEFAULT_FILE = "lpd.properties"
        private const val SYS_PREFIX = "lpd."
        private const val LIMITS_PREFIX = "limits."

        /**
         * Loads [file] (default: `lpd.properties` in the working directory, then on the classpath, if present),
         * then applies `lpd.*` system properties. Missing keys keep their defaults.
         */
        fun load(file: Path? = null): DetectorConfig {
            val props = Properties()
            val path = file ?: Path.of(DEFAULT_FILE)
            if (Files.isRegularFile(path)) {
                Files.newBufferedReader(path).use { props.load(it) }
            } else if (file != null) {
                throw IllegalArgumentException("Config file not found: $file")
            } else {
                DetectorConfig::class.java.getResourceAsStream("/$DEFAULT_FILE")?.use { props.load(it) }
            }
            for (name in System.getProperties().stringPropertyNames()) {
                if (name.startsWith(SYS_PREFIX)) props.setProperty(name.removePrefix(SYS_PREFIX), System.getProperty(name))
            }
            return fromProperties(props)
        }

        fun fromProperties(p: Properties): DetectorConfig {
            val d = DetectorConfig()
            fun str(key: String) = p.getProperty(key)?.trim()?.takeIf { it.isNotEmpty() }
            return DetectorConfig(
                backend = str("backend")?.let { if (it.equals("auto", true)) null else BackendKind.valueOf(it.uppercase()) },
                modelPath = str("onnx.modelPath")?.let { Path.of(it) } ?: d.modelPath,
                modelInputSize = str("onnx.inputSize")?.toInt() ?: d.modelInputSize,
                outputFormat = str("onnx.outputFormat")?.let { OutputFormat.valueOf(it.uppercase()) } ?: d.outputFormat,
                onnxThreads = str("onnx.threads")?.toInt() ?: d.onnxThreads,
                threshold = str("threshold")?.toDouble() ?: d.threshold,
                charVerification = str("onnx.charVerification")?.toBooleanStrict() ?: d.charVerification,
                candidateMinScore = str("candidateMinScore")?.toDouble() ?: d.candidateMinScore,
                suspectMinScore = str("suspectMinScore")?.toDouble() ?: d.suspectMinScore,
                qualityGate = str("qualityGate")?.toBooleanStrict() ?: d.qualityGate,
                unsuitablePolicy = str("unsuitablePolicy")?.let { UnsuitablePolicy.valueOf(it.uppercase()) } ?: d.unsuitablePolicy,
                minBoxAspect = str("geometry.minBoxAspect")?.toDouble() ?: d.minBoxAspect,
                maxBoxAspect = str("geometry.maxBoxAspect")?.toDouble() ?: d.maxBoxAspect,
                classicalMaxSide = str("classical.maxSide")?.toInt() ?: d.classicalMaxSide,
                limitOverrides = p.stringPropertyNames()
                    .filter { it.startsWith(LIMITS_PREFIX) }
                    .associate { it.removePrefix(LIMITS_PREFIX) to p.getProperty(it) },
            )
        }
    }
}
