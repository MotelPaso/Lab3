"""Configuración central del proyecto de reconocimiento de caracteres chinos."""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PRINTED_DIR = DATA_DIR / "printed"
PRINTED_IMAGES_DIR = PRINTED_DIR / "images"
PRINTED_METADATA_PATH = PRINTED_DIR / "metadata.csv"

CASIA_DIR = DATA_DIR / "casia"
CASIA_IMAGES_DIR = CASIA_DIR / "images"
CASIA_METADATA_PATH = CASIA_DIR / "metadata.csv"
CASIA_SUMMARY_PATH = CASIA_DIR / "summary.json"

SPLITS_ROOT = DATA_DIR / "splits"
PRINTED_SPLITS_DIR = SPLITS_ROOT / "printed"
CASIA_SPLITS_DIR = SPLITS_ROOT / "casia"
COMBINED_SPLITS_DIR = SPLITS_ROOT / "combined"

CACHE_DIR = DATA_DIR / "cache"
EXTERNAL_DIR = DATA_DIR / "external"  # reservado para descargas externas
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ---------------------------------------------------------------------------
# Clases
# ---------------------------------------------------------------------------
# 10 números chinos + 10 caracteres HSK-1 visualmente distinguibles.
CLASSES: list[str] = list("一二三四五六七八九十人大小上中国学生女水")
MEANING: list[str] = [
    "Uno",
    "Dos",
    "Tres",
    "Cuatro",
    "Cinco",
    "Seis",
    "Siete",
    "Ocho",
    "Nueve",
    "Diez",
    "Persona",
    "Grande",
    "Pequeño",
    "Arriba",
    "Medio / centro",
    "País",
    "Estudiar / aprender",
    "Estudiante / nacer",
    "Mujer",
    "Agua",
]
PINYIN: list[str] = [
    "yī",
    "èr",
    "sān",
    "sì",
    "wǔ",
    "liù",
    "qī",
    "bā",
    "jiǔ",
    "shí",
    "rén",
    "dà",
    "xiǎo",
    "shàng",
    "zhōng",
    "guó",
    "xué",
    "shēng",
    "nǚ",
    "shuǐ",
]
TRANSLATION: list[str] = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "person",
    "big / large",
    "small",
    "above / up",
    "middle / center",
    "country",
    "to study / to learn",
    "student / to be born",
    "woman",
    "water",
]
assert len(CLASSES) == len(set(CLASSES)) == 20, "El vocabulario debe tener 20 clases únicas"
assert len(MEANING) == len(PINYIN) == len(TRANSLATION) == len(CLASSES)

CLASS_INFO: dict[str, dict[str, str]] = {
    char: {"meaning": MEANING[i], "pinyin": PINYIN[i], "translation": TRANSLATION[i]}
    for i, char in enumerate(CLASSES)
}

CLASS_TO_ID: dict[str, int] = {char: i for i, char in enumerate(CLASSES)}
ID_TO_CLASS: dict[int, str] = {i: char for char, i in CLASS_TO_ID.items()}

# ---------------------------------------------------------------------------
# Parámetros del dataset impreso
# ---------------------------------------------------------------------------
SEED = 42
IMG_SIZE = 64          # resolución usada por el pipeline (PCA/clasificación)
RAW_SIZE = 128         # resolución de las imágenes crudas generadas
BASES_PER_CLASS = 100  # renders base por clase
VARIANTS_PER_BASE = 2  # variantes por render base -> 200 muestras/clase
SAMPLES_PER_CLASS = BASES_PER_CLASS * VARIANTS_PER_BASE

# ---------------------------------------------------------------------------
# Fuentes CJK disponibles en el sistema
# ---------------------------------------------------------------------------
FONT_DIR = Path("/usr/share/fonts/noto-cjk")
FONT_FILES: list[Path] = [
    FONT_DIR / "NotoSansCJK-Thin.ttc",
    FONT_DIR / "NotoSansCJK-Light.ttc",
    FONT_DIR / "NotoSansCJK-DemiLight.ttc",
    FONT_DIR / "NotoSansCJK-Regular.ttc",
    FONT_DIR / "NotoSansCJK-Medium.ttc",
    FONT_DIR / "NotoSansCJK-Bold.ttc",
    FONT_DIR / "NotoSansCJK-Black.ttc",
    FONT_DIR / "NotoSerifCJK-ExtraLight.ttc",
    FONT_DIR / "NotoSerifCJK-Light.ttc",
    FONT_DIR / "NotoSerifCJK-Regular.ttc",
    FONT_DIR / "NotoSerifCJK-Medium.ttc",
    FONT_DIR / "NotoSerifCJK-SemiBold.ttc",
    FONT_DIR / "NotoSerifCJK-Bold.ttc",
    FONT_DIR / "NotoSerifCJK-Black.ttc",
]
# En las colecciones .ttc: 0=JP, 1=KR, 2=SC, 3=TC, 4=HK
FONT_FACE_SC = 2


def check_fonts() -> list[Path]:
    """Devuelve las fuentes existentes; lanza error si falta alguna."""
    missing = [p for p in FONT_FILES if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Faltan fuentes CJK:\n" + "\n".join(str(p) for p in missing)
        )
    return FONT_FILES


# ---------------------------------------------------------------------------
# Claves de columnas
# ---------------------------------------------------------------------------
META_COLUMNS = [
    "path",
    "label",
    "class_id",
    "source",
    "font",
    "variant",
    "group_id",
    "params",
]
SPLIT_COLUMNS = ["path", "label", "class_id", "group_id", "source"]
