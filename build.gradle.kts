import java.net.URI
import java.security.MessageDigest

plugins {
    kotlin("jvm") version "2.2.0"
}

group = "lpdetector"
version = "0.1.0"

repositories {
    mavenCentral()
}

val javacppVersion = "1.5.11"
val opencvVersion = "4.10.0-$javacppVersion"
val openblasVersion = "0.3.28-$javacppVersion"

/** JavaCPP platform id of the build host, e.g. windows-x86_64, linux-x86_64, macosx-arm64. */
fun hostPlatform(): String {
    val os = System.getProperty("os.name").lowercase()
    val arch = System.getProperty("os.arch").lowercase()
    val o = when {
        os.contains("win") -> "windows"
        os.contains("mac") -> "macosx"
        else -> "linux"
    }
    val a = when (arch) {
        "amd64", "x86_64" -> "x86_64"
        "aarch64", "arm64" -> "arm64"
        else -> arch
    }
    return "$o-$a"
}

// Native OpenCV binaries to bundle. Defaults to the build host only (keeps downloads small);
// for a deployable artifact pass e.g. -PjavacppPlatforms=linux-x86_64,windows-x86_64
val javacppPlatforms: List<String> = ((findProperty("javacppPlatforms") as String?) ?: hostPlatform())
    .split(',').map { it.trim() }.filter { it.isNotEmpty() }

dependencies {
    implementation("com.microsoft.onnxruntime:onnxruntime:1.22.0")

    implementation("org.bytedeco:javacpp:$javacppVersion")
    implementation("org.bytedeco:opencv:$opencvVersion")
    implementation("org.bytedeco:openblas:$openblasVersion")
    javacppPlatforms.forEach { platform ->
        runtimeOnly("org.bytedeco:javacpp:$javacppVersion:$platform")
        runtimeOnly("org.bytedeco:opencv:$opencvVersion:$platform")
        runtimeOnly("org.bytedeco:openblas:$openblasVersion:$platform")
    }

    testImplementation(platform("org.junit:junit-bom:5.11.4"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

kotlin {
    jvmToolchain(17)
}

/** Forwards -Dlpd.* system properties from the Gradle command line to the forked JVM. */
fun JavaForkOptions.forwardLpdProperties() {
    System.getProperties()
        .filter { (k, _) -> k.toString().startsWith("lpd.") }
        .forEach { (k, v) -> systemProperty(k.toString(), v) }
}

// Pretrained plate detector from open-image-models (MIT). Pinned by SHA-256.
val modelUrl = "https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-s-608-license-plates-end2end.onnx"
val modelSha256 = "2b878b38d9aa07b6ddc3ea75c4ffcb39869bc5c218e0a14002f60ab2f7b0be9a"
val modelFile = layout.projectDirectory.file("models/yolo-v9-s-608-license-plates-end2end.onnx")

fun sha256(file: File): String = MessageDigest.getInstance("SHA-256").let { md ->
    file.inputStream().use { input ->
        val buf = ByteArray(1 shl 16)
        while (true) {
            val n = input.read(buf)
            if (n < 0) break
            md.update(buf, 0, n)
        }
    }
    md.digest().joinToString("") { "%02x".format(it) }
}

val downloadModel by tasks.registering {
    group = "license plate detector"
    description = "Download the ONNX plate model into models/ (skipped if present with the right checksum)"
    val target = modelFile.asFile
    outputs.file(target)
    onlyIf { !target.isFile || sha256(target) != modelSha256 }
    doLast {
        target.parentFile.mkdirs()
        val tmp = File(target.path + ".part")
        logger.lifecycle("Downloading $modelUrl")
        URI(modelUrl).toURL().openStream().use { input -> tmp.outputStream().use { input.copyTo(it) } }
        val actual = sha256(tmp)
        if (actual != modelSha256) {
            tmp.delete()
            throw GradleException("Checksum mismatch for the model: expected $modelSha256, got $actual")
        }
        tmp.renameTo(target)
    }
}

tasks.test {
    // ONNX tests need the model; -PskipModelDownload runs them as skipped instead (offline builds).
    if (!project.hasProperty("skipModelDownload")) dependsOn(downloadModel)
    useJUnitPlatform()
    maxHeapSize = "2g"
    workingDir = rootDir
    forwardLpdProperties()
    testLogging {
        events("passed", "skipped", "failed")
        showStandardStreams = true
        exceptionFormat = org.gradle.api.tasks.testing.logging.TestExceptionFormat.FULL
    }
}

fun registerTool(taskName: String, main: String, text: String) = tasks.register<JavaExec>(taskName) {
    group = "license plate detector"
    description = text
    classpath = sourceSets["main"].runtimeClasspath
    mainClass.set(main)
    workingDir = rootDir
    maxHeapSize = "2g"
    forwardLpdProperties()
}

registerTool("detect", "lpdetector.tools.DetectKt", "Run detection on images: --args=\"<image>... [--debug-dir dir]\"")
registerTool("evaluate", "lpdetector.tools.EvaluateKt", "Precision/recall over a folder: --args=\"--dir <dataset>\"")
registerTool("sweep", "lpdetector.tools.ConditionSweepKt", "Measure recall vs. degradation level: --args=\"--synthetic 60\"")
registerTool("generateSynthetic", "lpdetector.tools.GenerateSyntheticKt", "Write a synthetic UK plate dataset: --args=\"--out data/synthetic\"")
