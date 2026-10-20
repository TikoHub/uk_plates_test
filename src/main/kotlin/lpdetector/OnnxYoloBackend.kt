package lpdetector

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import org.bytedeco.javacpp.PointerScope
import org.bytedeco.opencv.opencv_core.Mat
import org.bytedeco.opencv.opencv_core.Scalar
import java.nio.FloatBuffer
import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.min
import org.bytedeco.opencv.global.opencv_core as core
import org.bytedeco.opencv.global.opencv_imgproc as imgproc

/**
 * YOLO plate detector running in ONNX Runtime.
 *
 * Preprocessing matches open-image-models / Ultralytics: letterbox to the model input with grey (114)
 * padding split evenly on both sides, BGR -> RGB, /255, NCHW float32.
 */
class OnnxYoloBackend(
    modelPath: Path,
    private val outputFormat: OutputFormat = OutputFormat.AUTO,
    fallbackInputSize: Int = 640,
    threads: Int = 0,
) : PlateBackend {
    override val kind = BackendKind.ONNX
    override val name: String = "onnx:${modelPath.fileName}"

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    private val inputName: String
    val inputWidth: Int
    val inputHeight: Int

    init {
        require(Files.isRegularFile(modelPath)) { "ONNX model not found: ${modelPath.toAbsolutePath()}" }
        val options = OrtSession.SessionOptions()
        options.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        if (threads > 0) options.setIntraOpNumThreads(threads)
        session = env.createSession(modelPath.toString(), options)
        inputName = session.inputNames.first()
        val shape = (session.inputInfo.getValue(inputName).info as TensorInfo).shape
        require(shape.size == 4) { "Expected NCHW input, got ${shape.contentToString()}" }
        inputHeight = if (shape[2] > 0) shape[2].toInt() else fallbackInputSize
        inputWidth = if (shape[3] > 0) shape[3].toInt() else fallbackInputSize
    }

    override fun inputScale(width: Int, height: Int): Double =
        min(inputWidth.toDouble() / width, inputHeight.toDouble() / height)

    override fun detect(bgr: Mat, minScore: Double): List<RawDetection> {
        val imageW = bgr.cols()
        val imageH = bgr.rows()
        val lb = PointerScope().use { letterbox(bgr) }
        val raw = OnnxTensor.createTensor(env, FloatBuffer.wrap(lb.chw), longArrayOf(1, 3, inputHeight.toLong(), inputWidth.toLong())).use { input ->
            session.run(mapOf(inputName to input)).use { result ->
                val out = result.get(0) as OnnxTensor
                val buf = out.floatBuffer ?: error("Model output is not float32")
                val data = FloatArray(buf.remaining())
                buf.get(data)
                YoloOutputDecoder.decode(data, out.info.shape, outputFormat, minScore)
            }
        }
        return raw.map { d ->
            val b = Box.ofCorners(
                (d.box.x - lb.padX) / lb.ratio, (d.box.y - lb.padY) / lb.ratio,
                (d.box.x2 - lb.padX) / lb.ratio, (d.box.y2 - lb.padY) / lb.ratio,
            ).clippedTo(imageW, imageH)
            RawDetection(b, d.score)
        }.filter { it.box.width >= 1 && it.box.height >= 1 }
    }

    private class Letterboxed(val chw: FloatArray, val ratio: Double, val padX: Double, val padY: Double)

    private fun letterbox(bgr: Mat): Letterboxed {
        val w = bgr.cols()
        val h = bgr.rows()
        val r = min(inputHeight.toDouble() / h, inputWidth.toDouble() / w)
        val newW = Math.rint(w * r).toInt()
        val newH = Math.rint(h * r).toInt()
        val dw = (inputWidth - newW) / 2.0
        val dh = (inputHeight - newH) / 2.0
        val resized = if (newW != w || newH != h) Cv.resize(bgr, newW, newH, imgproc.INTER_LINEAR) else bgr
        val top = Math.rint(dh - 0.1).toInt()
        val bottom = Math.rint(dh + 0.1).toInt()
        val left = Math.rint(dw - 0.1).toInt()
        val right = Math.rint(dw + 0.1).toInt()
        val padded = Mat()
        core.copyMakeBorder(resized, padded, top, bottom, left, right, core.BORDER_CONSTANT, Scalar(114.0, 114.0, 114.0, 0.0))
        check(padded.cols() == inputWidth && padded.rows() == inputHeight) { "Letterbox produced ${padded.cols()}x${padded.rows()}" }

        val bytes = Cv.bytes(padded)
        val plane = inputWidth * inputHeight
        val chw = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val b = bytes[i * 3].toInt() and 0xFF
            val g = bytes[i * 3 + 1].toInt() and 0xFF
            val rr = bytes[i * 3 + 2].toInt() and 0xFF
            chw[i] = rr / 255f
            chw[plane + i] = g / 255f
            chw[2 * plane + i] = b / 255f
        }
        return Letterboxed(chw, r, dw, dh)
    }

    override fun close() {
        session.close()
    }
}

/** Decodes YOLO output tensors into boxes in (letterboxed) model-input coordinates. */
internal object YoloOutputDecoder {
    fun decode(data: FloatArray, shape: LongArray, outputFormat: OutputFormat, minScore: Double): List<RawDetection> {
        val dims = shape.map { it.toInt() }
        val format = if (outputFormat != OutputFormat.AUTO) outputFormat else inferFormat(dims)
        return when (format) {
            OutputFormat.END2END -> rows(data, 7).mapNotNull { row ->
                val score = row[6].toDouble()
                if (score < minScore) null else RawDetection(Box.ofCorners(row[1].toDouble(), row[2].toDouble(), row[3].toDouble(), row[4].toDouble()), score)
            }
            OutputFormat.XYXY_SCORE_CLASS -> rows(data, 6).mapNotNull { row ->
                val score = row[4].toDouble()
                if (score < minScore) null else RawDetection(Box.ofCorners(row[0].toDouble(), row[1].toDouble(), row[2].toDouble(), row[3].toDouble()), score)
            }
            OutputFormat.RAW_YOLO -> decodeRaw(data, dims, minScore)
            OutputFormat.AUTO -> error("unreachable")
        }
    }

    fun inferFormat(dims: List<Int>): OutputFormat {
        val last = dims.last()
        return when {
            last == 7 && (dims.size == 2 || (dims.size == 3 && dims[0] == 1)) -> OutputFormat.END2END
            last == 6 && dims.size == 3 -> OutputFormat.XYXY_SCORE_CLASS
            dims.size == 3 -> OutputFormat.RAW_YOLO
            else -> error("Cannot infer output format from shape $dims; set onnx.outputFormat")
        }
    }

    private fun rows(data: FloatArray, width: Int): List<FloatArray> =
        (0 until data.size / width).map { i -> data.copyOfRange(i * width, (i + 1) * width) }

    private fun decodeRaw(data: FloatArray, dims: List<Int>, minScore: Double): List<RawDetection> {
        // Channels-first [1, 4 + nc, A] (Ultralytics default) or channels-last [1, A, 4 + nc].
        val channelsFirst = dims[1] < dims[2]
        val channels = if (channelsFirst) dims[1] else dims[2]
        val anchors = if (channelsFirst) dims[2] else dims[1]
        fun v(c: Int, a: Int): Float = if (channelsFirst) data[c * anchors + a] else data[a * channels + c]
        val out = ArrayList<RawDetection>()
        for (a in 0 until anchors) {
            var best = 0f
            for (c in 4 until channels) best = maxOf(best, v(c, a))
            if (best < minScore) continue
            val cx = v(0, a).toDouble()
            val cy = v(1, a).toDouble()
            val bw = v(2, a).toDouble()
            val bh = v(3, a).toDouble()
            out += RawDetection(Box(cx - bw / 2, cy - bh / 2, bw, bh), best.toDouble())
        }
        return nonMaxSuppression(out, 0.45, { it.box }, { it.score })
    }
}
