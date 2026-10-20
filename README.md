# UK license plate detector (Kotlin, JVM)

Отвечает на вопрос «есть ли на изображении британский номерной знак». Символы не распознаёт (OCR нет).

**Кратко на одной странице — [SUMMARY.md](SUMMARY.md)**: подход, результаты, примеры.

```kotlin
LicensePlateDetector(DetectorConfig.load()).use { detector ->
    val present: Boolean = detector.containsLicensePlate(image)   // BufferedImage
    val result = detector.detect(image)                           // вердикт, уверенность 0..1, координаты, условия
    println("${result.verdict} ${result.confidence} ${result.best?.box}")
}
```

Результаты:

| Бэкенд | Набор | Precision | Recall | Recall внутри рабочих условий | FPR | Задержка (медиана, CPU) |
|---|---|---|---|---|---|---|
| ONNX (YOLOv9-s, 608) | реальные фото Open Images: 630 с номерами + 235 трудных без номеров | 0.952 | 0.674 | 0.967 (отложенные знаки, 239 сочетаний условий) | 8.3 % | 75 мс |
| classical (OpenCV) | синтетика: 300 + 300 | 0.967 | 0.987 | 0.956 (206 сочетаний) | 3.6 % | 8 мс |

Recall ONNX по всему набору низкий, потому что большинство знаков в нём не британские или сняты вне рабочих условий. Пределы ONNX измерены на реальных фото, classical — на синтетике. Подробности и оговорки — в OPERATING_CONDITIONS.md.

Метод **не угадывает**. Если знак не найден, а изображение вне рабочих условий (темно, смазано, слишком мелко и т. п.), вердикт будет `IMAGE_UNSUITABLE` с перечнем причин. В этом случае `containsLicensePlate` по умолчанию бросает `UnsuitableImageException`. Рабочие условия и их проверка описаны в [OPERATING_CONDITIONS.md](OPERATING_CONDITIONS.md).

## Как устроено

| Компонент | Файл | Назначение |
|---|---|---|
| `LicensePlateDetector` | [LicensePlateDetector.kt](src/main/kotlin/lpdetector/LicensePlateDetector.kt) | Фасад: проверка качества → детекция → проверка символов → вердикт |
| `OnnxYoloBackend` | [OnnxYoloBackend.kt](src/main/kotlin/lpdetector/OnnxYoloBackend.kt) | Основной детектор: YOLO в ONNX Runtime (letterbox, декодирование выхода) |
| `ClassicalBackend` | [ClassicalBackend.kt](src/main/kotlin/lpdetector/ClassicalBackend.kt) | Запасной вариант без модели (OpenCV): Canny → морфология → контуры → фильтр по пропорциям → проверка ряда символов |
| `CharRowAnalyzer` | [CharRowAnalyzer.kt](src/main/kotlin/lpdetector/CharRowAnalyzer.kt) | Ищет ряд символов UK: бинаризация, компоненты связности, выравнивание, шаг 61 мм |
| `QualityGate` | [QualityGate.kt](src/main/kotlin/lpdetector/QualityGate.kt) | Метрики кадра и знака (яркость, размытие, контраст, блики, углы) и сравнение с пределами |
| `DetectorConfig`, `OperatingLimits` | [DetectorConfig.kt](src/main/kotlin/lpdetector/DetectorConfig.kt) | Порог, бэкенд, пределы рабочих условий |
| Инструменты | [tools/](src/main/kotlin/lpdetector/tools) | `detect`, `evaluate` (precision/recall), `sweep` (замер условий), `generateSynthetic` |
| Калибровка | [scripts/calibrate_limits.py](scripts/calibrate_limits.py) | подбор пределов рабочих условий по `joint.csv` из `sweep` |
| Реальные данные | [scripts/fetch_openimages.py](scripts/fetch_openimages.py) | набор Open Images V7 в формате `positive/` + `negative/` для `evaluate` и `sweep` |

Как принимается решение:
1. **Проверка кадра.** Если кадр меньше минимума, ответ сразу `IMAGE_UNSUITABLE`. Яркость, пересвет, размытие и шум тоже измеряются, но учитываются только для отрицательного ответа (см. п. 4).
2. **Детекция.** Бэкенд возвращает кандидатов с оценкой ≥ `candidateMinScore`.
3. **Проверка символов** (только для ONNX). Оценка модели умножается на `0.45 + 0.55·min(символов, 5)/5`. Так пустые рамки и наклейки в форме знака опускаются ниже порога, а у настоящего знака с 5–7 видимыми символами оценка не меняется.
4. **Вердикт:**
   - кандидат ≥ `threshold` → `PLATE_PRESENT`;
   - кадр вне условий → `IMAGE_UNSUITABLE`;
   - есть подозрительный кандидат (≥ `suspectMinScore`), нарушающий условия → `IMAGE_UNSUITABLE`;
   - иначе `NO_PLATE`.

## Требования

- JDK 17+ (проверено на Temurin 17.0.20). Gradle скачивается wrapper'ом.
- Нативные библиотеки OpenCV (bytedeco) и ONNX Runtime приходят из Maven Central. По умолчанию собираются только натив для текущей ОС. Для деплоя на другую платформу: `-PjavacppPlatforms=linux-x86_64,windows-x86_64`.

## Сборка и тесты

```bash
./gradlew build
```

```bash
./gradlew test
```

`test` сначала скачивает модель (задача `downloadModel`: 27 МБ, проверка SHA-256; если файл уже на месте, задача пропускается). Без сети запускайте с `-PskipModelDownload`: тесты ONNX-бэкенда тогда будут пропущены (skipped).

В PowerShell аргументы `-D...` нужно брать в кавычки: `.\gradlew.bat test "-Dlpd.backend=classical"`.

## Модель

По умолчанию используется `models/yolo-v9-s-608-license-plates-end2end.onnx` из [open-image-models](https://github.com/ankandrew/open-image-models) (MIT, 27 МБ, вход 608×608, NMS внутри графа). Скачать:

```bash
./gradlew downloadModel
```

Варианты меньше и быстрее (7.5 МБ): `yolo-v9-t-{640,512,416,384,256}-license-plates-end2end.onnx`. Путь задаётся в `onnx.modelPath`.

Если модели нет, а `backend=auto`, работает классический детектор.

**Своя модель.** Поддерживаются три формата выхода, формат определяется по форме тензора (`onnx.outputFormat=AUTO`):
- `END2END` — `[N,7]`: batch, x1, y1, x2, y2, class, score (open-image-models);
- `XYXY_SCORE_CLASS` — `[1,N,6]`: экспорт Ultralytics с `nms=True`;
- `RAW_YOLO` — `[1,4+nc,A]`: сырой выход YOLOv8/11, NMS выполняется в Kotlin.

Пример дообучения под UK на Ultralytics:

```bash
yolo detect train model=yolo11s.pt data=uk_plates.yaml imgsz=640 epochs=100
```

```bash
yolo export model=runs/detect/train/weights/best.pt format=onnx imgsz=640
```

После смены модели заново измерьте условия (`sweep`) и подберите порог (`evaluate`).

## Конфигурация

Файл `lpd.properties` в рабочем каталоге или на classpath (пример: [config/lpd.properties](config/lpd.properties)). Любой ключ можно переопределить системным свойством `-Dlpd.<ключ>=...`.

| Ключ | По умолчанию | Смысл |
|---|---|---|
| `backend` | `auto` | `onnx`, `classical`, `auto` |
| `threshold` | ONNX 0.45, classical 0.50 | порог уверенности для `true` |
| `unsuitablePolicy` | `THROW` | что делает `containsLicensePlate` при `IMAGE_UNSUITABLE`: `THROW`, `RETURN_FALSE`, `BEST_GUESS` |
| `qualityGate` | `true` | `false` — всегда отвечать да/нет |
| `onnx.charVerification` | `true` | проверка символов для ONNX |
| `limits.*` | см. OPERATING_CONDITIONS.md | пределы рабочих условий |

## Инструменты

Детекция с отладочными картинками (рамки и уверенность):

```bash
./gradlew detect --args="photo.jpg folder/ --debug-dir build/debug"
```

Оценка precision / recall / доли ошибок и развёртка по порогу:

```bash
./gradlew evaluate --args="--dir data/test --min-precision 0.95 --min-recall 0.90"
```

Структура папки — `positive/` + `negative/` (опционально с YOLO-разметкой `.txt` рядом с картинкой) или `images/` + `labels/`. Отчёт пишется в `build/reports/eval/`: `summary.txt` и `per_image.csv`. При невыполнении `--min-*` код возврата 1, так что команду можно использовать в CI.

Если у позитивов есть рамки, отчёт отдельно показывает знаки внутри рабочих условий (условия измеряются на размеченной рамке): сколько их, сколько найдено, сколько тихих пропусков. В развёртке по порогу для них есть столбец `recall(in)`, рядом `FPR(neg)` — доля негативов с рамкой выше порога.

То же в виде теста:

```bash
./gradlew test --tests "*EvaluationTest*folder*" -Dlpd.eval.dir=data/test -Dlpd.eval.minPrecision=0.95
```

Замер рабочих условий: recall при постепенном ухудшении каждого параметра, затем проверка случайными сочетаниями внутри пределов:

```bash
./gradlew sweep --args="--synthetic 60"
```

```bash
./gradlew sweep --args="--dir data/real --limit 200"
```

Ключи `sweep`:
- `--sweeps none` — только случайные сочетания, без однофакторных кривых;
- `--envelope N` — число случайных сочетаний;
- `--skip N` — пропустить первые N позитивов (например, использованных при калибровке);
- `--no-baseline-filter` — брать и знаки, которые детектор не находит на исходном кадре (на реальных данных это обязательно, иначе гарантия завышена);
- `--seed`, `--out`.

`sweep` также пишет `joint.csv`: условия, измеренные на эталонном знаке для каждого случайного сочетания, плюс отметка, найден ли знак. По этому файлу подбираются пределы рабочих условий. Жадный поиск находит наибольшую область, в которой recall не ниже целевого (только стандартная библиотека Python):

```bash
python scripts/calibrate_limits.py build/reports/sweep-onnx/joint.csv --target 0.97
```

Скрипт печатает строки `limits.*=...` для `lpd.properties` и для каждого предела — диапазон, который покрыли образцы внутри области. Можно передать несколько `joint.csv`, они объединяются. Порядок полной перекалибровки описан в разделе 6 OPERATING_CONDITIONS.md.

Набор реальных фото, на котором измерены пределы ONNX (Open Images V7, validation, ≈ 260 МБ), собирается скриптом:

```bash
python -I scripts/fetch_openimages.py --out data/real
```

Синтетический набор UK-номеров с разметкой:

```bash
./gradlew generateSynthetic --args="--out data/synthetic --positives 300 --negatives 300"
```

## Где взять тестовые изображения

| Набор | Что внутри | Лицензия / доступ |
|---|---|---|
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), класс *Vehicle registration plate* | тысячи фото с рамками номеров разных стран, британских меньшинство. В validation-части 630 пригодных позитивов и 235 проверенных негативов, их собирает `scripts/fetch_openimages.py` | аннотации CC BY 4.0, изображения CC BY 2.0 |
| [UK Licence Plate Synthetic Images (UCLan)](https://data.lancashire.ac.uk/id/eprint/307/) | синтетические британские знаки (белые/жёлтые, с аугментацией), ~1 ГБ | CC BY-ND 3.0 |
| [Roboflow Universe](https://universe.roboflow.com/search?q=uk%20license%20plate) — поиск «uk license plate» | несколько наборов с британскими номерами в формате YOLO | у каждого своя, проверяйте |
| [Kaggle: Car License Plate Detection (andrewmvd)](https://www.kaggle.com/datasets/andrewmvd/car-plate-detection) | 433 фото с рамками, номера разных стран | CC0 |
| [UC3M-LP](https://lsi.uc3m.es/) | испанские (ЕС) номера, полигоны и символы | для исследований |
| Коммерческие: [Unidata UK LP](https://unidata.pro/datasets/united-kingdom-license-plate-detection-dataset) | ~119 тыс. британских кадров | платно |

Для честной оценки нужны свои кадры с целевых камер: 300+ позитивов и 300+ негативов из тех же сцен (улицы, парковки, машины без видимого номера). Номерные знаки в Великобритании могут считаться персональными данными (UK GDPR), поэтому храните наборы соответственно.

## Ограничения

- Только стандартный британский знак 520×111 мм. Квадратные (279×203), мотоциклетные знаки и знаки с нестандартным шрифтом или раскладкой вне гарантий.
- Пределы classical измерены на синтетических сценах, пределы ONNX — на реальных фото Open Images, где большинство знаков не британские. Перед продакшеном перемерьте их на своих кадрах (`evaluate`, `sweep`, раздел 6 OPERATING_CONDITIONS.md).
- Оценки yaw и pitch рассчитаны на британский шаг символов. На знаках других стран yaw завышается, pitch занижается.
- ONNX-модель обучена на номерах многих стран и не знает специфику UK. Для максимального качества её стоит дообучить на британских кадрах.
