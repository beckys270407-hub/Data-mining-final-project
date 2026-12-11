"""Etapa 1 — Auditoría, limpieza y transformación del dataset de anime.

Entrada : data/raw/anime-standalone.csv  (nunca se modifica)
Salidas : data/processed/anime_clean.csv
          data/processed/anime_generos.csv
          data/processed/anime_estudios.csv
          outputs/figures/fig00_calidad_datos.png
          outputs/results/calidad.json
"""
from __future__ import annotations

import hashlib
import urllib.request
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import (
    DATA_PROCESSED, FIGURES, MEDIA_ES, MEDIA_SHORT, PALETTE, RATING_ES, RAW_CSV,
    SCORE_THRESHOLD, STATUS_ES,
)
from .utils import num, save_fig, save_json, save_table, set_style

CURRENT_YEAR = 2026
RAW_URL = ("https://raw.githubusercontent.com/meesvandongen/anime-dataset/"
           "main/data/anime-standalone.csv")


def asegurar_raw() -> None:
    """Descarga el CSV solo si no existe; nunca sobrescribe la copia local."""
    if RAW_CSV.exists():
        print(f"  [datos] copia local encontrada: {RAW_CSV.name} "
              f"({RAW_CSV.stat().st_size / 1_000_000:.1f} MB)")
        return
    RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"  [datos] descargando {RAW_URL}")
    urllib.request.urlretrieve(RAW_URL, RAW_CSV)
    print(f"  [datos] guardado en {RAW_CSV} "
          f"({RAW_CSV.stat().st_size / 1_000_000:.1f} MB)")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cargar_y_limpiar() -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(RAW_CSV)
    n_raw, c_raw = raw.shape
    df = raw.copy()

    # Texto: recortar espacios y convertir cadenas vacías en ausentes.
    obj_cols = df.select_dtypes(include=["object", "string"]).columns
    for c in obj_cols:
        df[c] = df[c].astype("string").str.strip()
    df = df.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})

    # Nombres de columnas en formato consistente (se conservan los del CSV).
    df.columns = [c.strip() for c in df.columns]

    # Fechas: el archivo mezcla fechas completas (YYYY-MM-DD), mes (YYYY-MM)
    # y año (YYYY). Se interpretan sin inventar el día.
    df["start_date_dt"] = pd.to_datetime(df["start_date"], errors="coerce", format="mixed")
    df["end_date_dt"] = pd.to_datetime(df["end_date"], errors="coerce", format="mixed")

    # Numéricos: garantizar tipos y rangos válidos.
    for c in ["mean", "rank", "num_list_users", "num_scoring_users",
              "num_episodes", "average_episode_duration"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df.loc[(df["mean"] < 0) | (df["mean"] > 10), "mean"] = np.nan
    df.loc[df["num_list_users"] < 0, "num_list_users"] = np.nan
    df.loc[df["num_scoring_users"] < 0, "num_scoring_users"] = np.nan
    df.loc[df["num_episodes"] < 0, "num_episodes"] = np.nan
    df.loc[df["average_episode_duration"] < 0, "average_episode_duration"] = np.nan

    # Ceros que representan "sin dato" en duración. Los episodios en 0 se
    # conservan y se marcan: suelen ser emisiones anunciadas o sin episodios.
    df["duracion_desconocida"] = (df["average_episode_duration"].fillna(0) == 0).astype(int)
    df.loc[df["average_episode_duration"] == 0, "average_episode_duration"] = np.nan
    df["duracion_min"] = df["average_episode_duration"] / 60.0

    # Fechas incoherentes o futuras: se marcan, no se eliminan.
    df["fecha_invalida"] = df["start_date_dt"].isna().astype(int)
    df["fecha_futura"] = (df["start_date_dt"] > pd.Timestamp(f"{CURRENT_YEAR}-12-31")).astype(int)
    df["duracion_dias"] = (df["end_date_dt"] - df["start_date_dt"]).dt.days
    df.loc[df["duracion_dias"] < 0, "duracion_dias"] = np.nan

    # Derivadas temporales.
    df["anio"] = df["start_date_dt"].dt.year
    df["decada"] = (df["anio"] // 10 * 10).astype("Int64")
    df["mes"] = df["start_date_dt"].dt.month
    df["antiguedad"] = CURRENT_YEAR - df["anio"]

    # Categóricas con etiquetas en español (se conserva el valor original).
    df["formato"] = df["media_type"].map(MEDIA_ES).fillna(df["media_type"])
    df["estado"] = df["status"].map(STATUS_ES).fillna(df["status"])
    df["clasificacion"] = df["rating"].map(RATING_ES).fillna("No disponible")
    df.loc[df["rating"].isna(), "clasificacion"] = "No disponible"

    # Genéricos y estudios: número de etiquetas y etiqueta principal.
    def split_labels(s):
        if pd.isna(s):
            return []
        return [p.strip() for p in str(s).split(",") if p.strip()]

    df["lista_generos"] = df["genres"].apply(split_labels)
    df["lista_estudios"] = df["studios"].apply(split_labels)
    df["n_generos"] = df["lista_generos"].apply(len)
    df["n_estudios"] = df["lista_estudios"].apply(len)
    df["genero_principal"] = df["lista_generos"].apply(lambda x: x[0] if x else "No disponible")
    df["estudio_principal"] = df["lista_estudios"].apply(lambda x: x[0] if x else "No disponible")

    # Popularidad y escala: transformaciones logarítmicas para modelado.
    df["log_usuarios"] = np.log1p(df["num_list_users"])
    df["log_scoring"] = np.log1p(df["num_scoring_users"])
    df["log_episodios"] = np.log1p(df["num_episodes"].fillna(0))
    df["tasa_puntuacion"] = np.where(
        df["num_list_users"] > 0,
        df["num_scoring_users"] / df["num_list_users"],
        np.nan,
    )

    # Variables objetivo.
    df["tiene_puntuacion"] = df["mean"].notna().astype(int)
    df["exitoso"] = np.where(df["mean"].notna(),
                             (df["mean"] >= SCORE_THRESHOLD).astype(int), np.nan)

    # La columna rank está perfectamente determinada por mean (fuga de
    # información). Se conserva para auditoría, pero se excluye de los modelos.

    # Orden de columnas legible.
    first = ["id", "title", "mean", "rank", "num_list_users", "num_scoring_users",
             "num_episodes", "duracion_min", "anio", "decada", "formato", "estado",
             "clasificacion", "genero_principal", "estudio_principal",
             "n_generos", "n_estudios", "exitoso"]
    rest = [c for c in df.columns if c not in first]
    df = df[first + rest]

    # ------------------------------------------------------------------
    # Resumen de calidad
    # ------------------------------------------------------------------
    missing = (
        pd.DataFrame({
            "variable": raw.columns,
            "ausentes": [int(raw[c].isna().sum()) for c in raw.columns],
        })
        .assign(porcentaje=lambda d: d["ausentes"] / n_raw * 100)
        .sort_values("ausentes", ascending=False)
    )
    missing["porcentaje"] = missing["porcentaje"].round(2)

    calidad = {
        "fuente": "https://raw.githubusercontent.com/meesvandongen/anime-dataset/main/data/anime-standalone.csv",
        "repositorio": "https://github.com/meesvandongen/anime-dataset",
        "fecha_descarga": datetime.fromtimestamp(RAW_CSV.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
        "sha256": sha256(RAW_CSV),
        "bytes": RAW_CSV.stat().st_size,
        "filas": int(n_raw),
        "columnas": int(c_raw),
        "duplicados_id": int(raw["id"].duplicated().sum()),
        "duplicados_titulo": int(raw["title"].duplicated().sum()),
        "puntuacion_valida": int(df["mean"].notna().sum()),
        "cobertura_puntuacion": float(df["mean"].notna().mean() * 100),
        "estudios_informados": int(df["studios"].notna().sum()),
        "cobertura_estudios": float(df["studios"].notna().mean() * 100),
        "generos_informados": int(df["genres"].notna().sum()),
        "cobertura_generos": float(df["genres"].notna().mean() * 100),
        "rating_ausente": int(df["rating"].isna().sum()),
        "end_date_ausente": int(df["end_date"].isna().sum()),
        "fechas_inicio_invalidas": int(df["start_date_dt"].isna().sum()),
        "fechas_futuras": int(df["fecha_futura"].sum()),
        "duraciones_desconocidas": int(df["duracion_desconocida"].sum()),
        "episodios_cero": int((df["num_episodes"] == 0).sum()),
        "duracion_negativa": int((df["duracion_dias"] < 0).sum()),
        "anio_min": int(df["anio"].min()),
        "anio_max": int(df["anio"].max()),
        "puntuacion_min": float(df["mean"].min()),
        "puntuacion_max": float(df["mean"].max()),
        "puntuacion_media": float(df["mean"].mean()),
        "puntuacion_mediana": float(df["mean"].median()),
        "exitosos": int(np.nansum(df["exitoso"])),
        "tasa_exito": float(np.nanmean(df["exitoso"]) * 100),
        "faltantes": missing.to_dict(orient="records"),
    }
    return df, calidad


def tablas_largas(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = ["id", "title", "mean", "anio", "decada", "media_type", "formato",
            "num_list_users", "num_episodes", "exitoso"]

    gen = df[base + ["lista_generos"]].explode("lista_generos")
    gen = gen.rename(columns={"lista_generos": "genero"})
    gen = gen[gen["genero"].notna() & (gen["genero"] != "")].copy()
    gen["es_principal"] = (
        gen["genero"] == gen.groupby("id")["genero"].transform("first")
    ).astype(int)

    est = df[base + ["lista_estudios"]].explode("lista_estudios")
    est = est.rename(columns={"lista_estudios": "estudio"})
    est = est[est["estudio"].notna() & (est["estudio"] != "")].copy()
    est["es_principal"] = (
        est["estudio"] == est.groupby("id")["estudio"].transform("first")
    ).astype(int)
    return gen, est


def figura_calidad(df: pd.DataFrame, calidad: dict) -> None:
    set_style()
    miss = pd.DataFrame(calidad["faltantes"]).sort_values("porcentaje", ascending=True)
    miss = miss[miss["ausentes"] > 0]

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9),
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    colors = [PALETTE["coral"] if p >= 20 else PALETTE["gold"] if p >= 5 else PALETTE["teal"]
              for p in miss["porcentaje"]]
    ax.barh(miss["variable"], miss["porcentaje"], color=colors, height=0.68)
    for y, (v, p) in enumerate(zip(miss["ausentes"], miss["porcentaje"])):
        ax.text(p + 0.7, y, f"{p:.1f}%  (n={v:,})".replace(",", "."),
                va="center", fontsize=8.5, color=PALETTE["navy"])
    ax.set_xlim(0, max(miss["porcentaje"]) * 1.38)
    ax.set_xlabel("Porcentaje de valores ausentes")
    ax.set_title("Valores ausentes por variable")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    cobertura = pd.Series({
        "Puntuación": calidad["cobertura_puntuacion"],
        "Géneros": calidad["cobertura_generos"],
        "Estudios": calidad["cobertura_estudios"],
        "Rating": (1 - calidad["rating_ausente"] / calidad["filas"]) * 100,
        "Fecha fin": (1 - calidad["end_date_ausente"] / calidad["filas"]) * 100,
    }).sort_values()
    bars = ax.barh(cobertura.index, cobertura.values, color=PALETTE["navy_soft"], height=0.55)
    for b, v in zip(bars, cobertura.values):
        ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%",
                va="center", fontsize=9, color=PALETTE["navy"])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Cobertura de datos (%)")
    ax.set_title("Cobertura de las variables clave")
    ax.grid(axis="y", visible=False)

    fig.suptitle("Auditoría de calidad del corpus MyAnimeList",
                 fontsize=17, fontweight="bold", color=PALETTE["navy"], y=1.03)
    fig.text(0.5, -0.06,
             f"{calidad['filas']:,} registros · {calidad['columnas']} variables · "
             f"descarga {calidad['fecha_descarga']}".replace(",", "."),
             ha="center", fontsize=9.5, color=PALETTE["gray"])
    save_fig(fig, "fig00_calidad_datos.png")


def main() -> None:
    asegurar_raw()
    df, calidad = cargar_y_limpiar()
    gen, est = tablas_largas(df)

    df.to_csv(DATA_PROCESSED / "anime_clean.csv", index=False, encoding="utf-8-sig")
    gen.to_csv(DATA_PROCESSED / "anime_generos.csv", index=False, encoding="utf-8-sig")
    est.to_csv(DATA_PROCESSED / "anime_estudios.csv", index=False, encoding="utf-8-sig")

    save_json(calidad, "calidad.json")
    pd.DataFrame(calidad["faltantes"]).to_csv(
        FIGURES.parent / "tables" / "tab00_calidad.csv", index=False, encoding="utf-8-sig"
    )
    figura_calidad(df, calidad)

    print("\nResumen de calidad")
    print(f"  Filas: {calidad['filas']:,} | Columnas: {calidad['columnas']}")
    print(f"  Puntuación válida: {calidad['puntuacion_valida']:,} "
          f"({calidad['cobertura_puntuacion']:.2f}%)")
    print(f"  Géneros: {gen.shape[0]:,} etiquetas | Estudios: {est.shape[0]:,} etiquetas")
    print(f"  Tasa de alta valoración (mean >= 7.0): {calidad['tasa_exito']:.2f}% "
          f"de los puntuados")


if __name__ == "__main__":
    main()
