"""Configuración central del proyecto de minería de datos (anime)."""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas (siempre relativas a la raíz del proyecto)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
TABLES = OUTPUTS / "tables"
RESULTS = OUTPUTS / "results"

RAW_CSV = DATA_RAW / "anime-standalone.csv"

for _p in (DATA_RAW, DATA_PROCESSED, OUTPUTS, FIGURES, TABLES, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Parámetros analíticos
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Umbral de "alta valoración" para la tarea de clasificación.
# La mediana del corpus puntuado es ~6.44 y el percentil 75 ~7.08;
# 7.0 se usa como nota de "notable" y mantiene una clase positiva razonable.
SCORE_THRESHOLD = 7.0

MIN_GENRE_N = 100      # mínimo de títulos puntuados para comparar un género
MIN_STUDIO_N = 30      # mínimo de títulos puntuados para comparar un estudio
TOP_N_GENRES = 15
TOP_N_STUDIOS = 12
ALPHA = 0.05
BOOTSTRAP_N = 2000

# ---------------------------------------------------------------------------
# Estilo visual
# ---------------------------------------------------------------------------
PALETTE = {
    "navy": "#14213D",
    "navy_soft": "#243B6B",
    "coral": "#E76F51",
    "teal": "#2A9D8F",
    "gold": "#E9C46A",
    "gray": "#6C757D",
    "light": "#F4F1EA",
    "red": "#C0392B",
    "blue": "#3A86FF",
    "green": "#2B9348",
    "purple": "#7B2CBF",
}
CATEGORICAL = [
    PALETTE["navy"], PALETTE["coral"], PALETTE["teal"], PALETTE["gold"],
    PALETTE["purple"], PALETTE["blue"], PALETTE["green"], PALETTE["gray"],
]

# Etiquetas en español para las categorías del dataset.
MEDIA_ES = {
    "tv": "TV",
    "movie": "Película",
    "ova": "OVA",
    "ona": "ONA",
    "special": "Especial",
    "tv_special": "Especial TV",
    "music": "Música",
    "cm": "Anuncio",
    "pv": "Promocional",
    "unknown": "Desconocido",
}
STATUS_ES = {
    "finished_airing": "Finalizado",
    "currently_airing": "En emisión",
    "not_yet_aired": "Por emitir",
}
RATING_ES = {
    "g": "G (todas las edades)",
    "pg": "PG (infantil)",
    "pg_13": "PG-13 (adolescentes)",
    "r": "R (17+)",
    "r+": "R+ (violencia)",
    "rx": "RX (adulto)",
    "No disponible": "No disponible",
}

# Etiquetas cortas para gráficos
MEDIA_SHORT = {
    "tv": "TV", "movie": "Película", "ova": "OVA", "ona": "ONA",
    "special": "Especial", "tv_special": "Esp. TV", "music": "Música",
    "cm": "Anuncio", "pv": "Promo", "unknown": "Desc.",
}


def media_label(value: str) -> str:
    return MEDIA_ES.get(value, value)


def status_label(value: str) -> str:
    return STATUS_ES.get(value, value)


def rating_label(value: str) -> str:
    return RATING_ES.get(value, value)
