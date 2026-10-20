package lpdetector

/**
 * Geometry of the standard UK oblong number plate (BS AU 145e), in millimetres.
 * Front plates: black characters on white; rear plates: black characters on yellow.
 * Current format since 2001: two letters, two digits, space, three letters ("AB12 CDE").
 */
object UkPlate {
    const val WIDTH_MM = 520.0
    const val HEIGHT_MM = 111.0
    const val CHAR_HEIGHT_MM = 79.0
    const val CHAR_WIDTH_MM = 50.0
    const val STROKE_MM = 14.0
    const val CHAR_GAP_MM = 11.0
    const val GROUP_GAP_MM = 33.0
    const val MARGIN_MM = 11.0
    const val STANDARD_CHARS = 7

    /** Width / height of the plate, ~4.68. */
    const val ASPECT = WIDTH_MM / HEIGHT_MM

    /** Character height / plate height, ~0.71. */
    const val CHAR_TO_PLATE_HEIGHT = CHAR_HEIGHT_MM / HEIGHT_MM

    /** Character height / plate width, ~0.152. */
    const val CHAR_HEIGHT_TO_PLATE_WIDTH = CHAR_HEIGHT_MM / WIDTH_MM

    /** Stroke width / plate width, ~0.027. */
    const val STROKE_TO_PLATE_WIDTH = STROKE_MM / WIDTH_MM

    /** Character width / character height, ~0.63. */
    const val CHAR_ASPECT = CHAR_WIDTH_MM / CHAR_HEIGHT_MM

    /** Centre-to-centre distance of neighbouring characters / character height, ~0.77. */
    const val PITCH_TO_CHAR_HEIGHT = (CHAR_WIDTH_MM + CHAR_GAP_MM) / CHAR_HEIGHT_MM

    /** Length of the 7-character row: 7*50 + 5*11 + 33 = 438 mm. */
    const val ROW_LENGTH_MM = STANDARD_CHARS * CHAR_WIDTH_MM + 5 * CHAR_GAP_MM + GROUP_GAP_MM
}
