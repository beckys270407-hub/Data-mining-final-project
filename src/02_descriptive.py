"""Etapa 2 — Análisis descriptivo.

Aplica medidas de tendencia central, dispersión y forma; distribuciones;
comparaciones por formato, género y estudio; evolución temporal y técnicas
visuales vistas en el material de Análisis Descriptivo (histograma, caja y
bigote, Q-Q, dispersión, heatmap, nube de palabras, barras paralelas, líneas
y circular).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy import stats
from wordcloud import WordCloud

from .config import (
    DATA_PROCESSED, FIGURES, MIN_GENRE_N, MIN_STUDIO_N, PALETTE, CATEGORICAL,
    SCORE_THRESHOLD,
)
from .utils import (
    bootstrap_ci, num, pct, save_fig, save_json, save_table, set_style,
)

MILES = FuncFormatter(lambda x, _: f"{x:,.0f}".replace(",", "."))
DEC = FuncFormatter(lambda x, _: f"{x:,.1f}".replace(",", "X").replace(".", ",").replace("X", "."))

NUM_VARS = {
    "mean": "Puntuación media",
    "num_list_users": "Usuarios en listas",
    "num_scoring_users": "Usuarios que puntúan",
    "num_episodes": "Episodios",
    "duracion_min": "Duración por episodio (min)",
    "anio": "Año de estreno",
    "n_generos": "N.º de géneros",
    "n_estudios": "N.º de estudios",
}


def resumen_numerico(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col, label in NUM_VARS.items():
        s = df[col].dropna().astype(float)
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = bootstrap_ci(s.values, n_boot=1000)
        mode = s.mode()
        rows.append({
            "variable": col,
            "etiqueta": label,
            "n": int(s.size),
            "ausentes": int(df[col].isna().sum()),
            "media": s.mean(),
            "mediana": s.median(),
            "moda": float(mode.iloc[0]) if len(mode) else np.nan,
            "desv_est": s.std(ddof=1),
            "varianza": s.var(ddof=1),
            "cv_%": s.std(ddof=1) / s.mean() * 100 if s.mean() else np.nan,
            "min": s.min(),
            "q1": q1,
            "q3": q3,
            "max": s.max(),
            "iqr": iqr,
            "sesgo": s.skew(),
            "curtosis": s.kurt(),
            "ic95_inf": lo,
            "ic95_sup": hi,
        })
    out = pd.DataFrame(rows)
    return out.round(4)


def frecuencias(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for col, label in [("formato", "Formato"), ("estado", "Estado"),
                       ("clasificacion", "Clasificación")]:
        vc = df[col].value_counts(dropna=False)
        tmp = pd.DataFrame({
            "variable": label,
            "categoria": vc.index.astype(str),
            "n": vc.values,
            "porcentaje": vc.values / len(df) * 100,
        })
        frames.append(tmp)
    return pd.concat(frames, ignore_index=True).round(2)


def resumen_generos(gen: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    g = gen.dropna(subset=["mean"]).copy()
    total = len(df)
    rows = []
    for name, grp in g.groupby("genero"):
        s = grp["mean"].astype(float)
        if len(s) < MIN_GENRE_N:
            continue
        lo, hi = bootstrap_ci(s.values, n_boot=1000)
        rows.append({
            "genero": name,
            "n": int(len(s)),
            "titulos_%": len(s) / total * 100,
            "media": s.mean(),
            "mediana": s.median(),
            "desv_est": s.std(ddof=1),
            "ic95_inf": lo,
            "ic95_sup": hi,
        })
    return pd.DataFrame(rows).sort_values("media", ascending=False).round(4)


def resumen_estudios(est: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    e = est.dropna(subset=["mean"]).copy()
    total = len(df)
    rows = []
    for name, grp in e.groupby("estudio"):
        s = grp["mean"].astype(float)
        if len(s) < MIN_STUDIO_N:
            continue
        lo, hi = bootstrap_ci(s.values, n_boot=1000)
        rows.append({
            "estudio": name,
            "n": int(len(s)),
            "titulos_%": len(s) / total * 100,
            "media": s.mean(),
            "mediana": s.median(),
            "desv_est": s.std(ddof=1),
            "ic95_inf": lo,
            "ic95_sup": hi,
        })
    return pd.DataFrame(rows).sort_values("media", ascending=False).round(4)


def resumen_anual(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["mean", "anio"]).copy()
    d = d[(d["anio"] >= 1950) & (d["anio"] <= 2026)]
    rows = []
    for year, grp in d.groupby("anio"):
        s = grp["mean"].astype(float)
        lo, hi = bootstrap_ci(s.values, n_boot=500)
        rows.append({
            "anio": int(year), "n": int(len(s)), "media": s.mean(),
            "mediana": s.median(), "desv_est": s.std(ddof=1),
            "ic95_inf": lo, "ic95_sup": hi,
        })
    return pd.DataFrame(rows).round(3)


def figura_distribucion(df: pd.DataFrame, res: pd.DataFrame) -> None:
    s = df["mean"].dropna()
    fig = plt.figure(figsize=(11.6, 6.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[4.2, 1.1], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1], sharex=ax)

    ax.hist(s, bins=46, color=PALETTE["navy_soft"], alpha=0.88,
            edgecolor="white", linewidth=0.5, density=True)
    kde_x = np.linspace(s.min(), s.max(), 400)
    ax.plot(kde_x, stats.gaussian_kde(s)(kde_x), color=PALETTE["coral"], lw=2.4)
    ax.axvline(s.mean(), color=PALETTE["coral"], ls="--", lw=1.6)
    ax.axvline(s.median(), color=PALETTE["gold"], ls=":", lw=2.0)
    ax.axvline(SCORE_THRESHOLD, color=PALETTE["teal"], ls="-.", lw=1.4, alpha=0.9)

    row = res.set_index("variable").loc["mean"]
    txt = (f"n = {int(row.n):,}\nMedia = {row.media:.2f}\n"
           f"Mediana = {row.mediana:.2f}\nDesv. est. = {row.desv_est:.2f}\n"
           f"Sesgo = {row.sesgo:.2f}\nCurtosis = {row.curtosis:.2f}")
    ax.text(0.985, 0.96, txt.replace(",", "."), transform=ax.transAxes, ha="right", va="top",
            fontsize=9.5, color=PALETTE["navy"], linespacing=1.5,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F8F9FA", edgecolor="#DEE2E6"))
    ax.set_ylabel("Densidad")
    ax.set_title("Distribución de las puntuaciones de MyAnimeList")
    ax.legend(handles=[
        Line2D([0], [0], color=PALETTE["coral"], ls="--", lw=1.6, label="Media"),
        Line2D([0], [0], color=PALETTE["gold"], ls=":", lw=2.0, label="Mediana"),
        Line2D([0], [0], color=PALETTE["teal"], ls="-.", lw=1.4,
               label=f"Umbral de alta valoración ({SCORE_THRESHOLD:.1f})"),
    ], loc="upper left", ncol=1, fontsize=8.6)
    ax.set_xlim(1.5, 9.5)

    axb.boxplot(s, orientation="horizontal", widths=0.42, patch_artist=True,
                boxprops=dict(facecolor="#DCE6F2", edgecolor=PALETTE["navy"]),
                medianprops=dict(color=PALETTE["coral"], lw=2),
                whiskerprops=dict(color=PALETTE["navy"]),
                capprops=dict(color=PALETTE["navy"]),
                flierprops=dict(marker="o", markersize=2.5, alpha=0.25,
                                markerfacecolor=PALETTE["gray"], markeredgecolor="none"))
    axb.set_yticks([])
    axb.set_xlabel("Puntuación media (mean)")
    axb.grid(axis="y", visible=False)
    save_fig(fig, "fig01_distribucion_puntuacion.png")


def figura_cajas_formato(df: pd.DataFrame) -> pd.DataFrame:
    d = df.dropna(subset=["mean", "formato"]).copy()
    counts = d["formato"].value_counts()
    keep = counts[counts >= 100].index
    d = d[d["formato"].isin(keep)]
    order = d.groupby("formato")["mean"].median().sort_values().index.tolist()
    n_order = [int((d["formato"] == f).sum()) for f in order]

    fig, ax = plt.subplots(figsize=(12.2, 6.1))
    sns.boxplot(data=d, y="formato", x="mean", order=order, ax=ax,
                color="#DCE6F2", width=0.58, linewidth=0.9,
                flierprops=dict(marker="o", markersize=2, alpha=0.15,
                                markerfacecolor=PALETTE["gray"], markeredgecolor="none"),
                medianprops=dict(color=PALETTE["coral"], lw=2))
    means = d.groupby("formato")["mean"].mean().reindex(order)
    ax.scatter(means.values, range(len(order)), marker="D", s=32,
               color=PALETTE["navy"], zorder=5, label="Media")
    for i, (f, n) in enumerate(zip(order, n_order)):
        ax.text(9.62, i, f"n={n:,}".replace(",", "."), va="center", fontsize=8.5,
                color=PALETTE["gray"])
    ax.set_xlim(1.5, 9.85)
    ax.set_xlabel("Puntuación media")
    ax.set_ylabel("")
    ax.set_title("Puntuación por formato de producción")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig02_cajas_formato.png")
    return d


def figura_qq(df: pd.DataFrame) -> None:
    s = df["mean"].dropna()
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    (osm, osr), (slope, intercept, r) = stats.probplot(s, dist="norm", fit=True)
    ax.scatter(osm, osr, s=5, alpha=0.35, color=PALETTE["teal"], edgecolor="none")
    ax.plot(osm, slope * osm + intercept, color=PALETTE["coral"], lw=2,
            label="Línea de normalidad")
    dag = stats.normaltest(s)
    ax.set_title("Gráfico Q-Q de la puntuación frente a una normal")
    ax.set_xlabel("Cuantiles teóricos (normal estándar)")
    ax.set_ylabel("Cuantiles observados")
    ax.legend(loc="upper left")
    ax.text(0.98, 0.05,
            f"D'Agostino K² = {dag.statistic:.1f}\np {('< .001') if dag.pvalue < .001 else f'= {dag.pvalue:.3f}'}\n"
            f"Sesgo = {s.skew():.2f} · Curtosis = {s.kurt():.2f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=9,
            color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8F9FA", edgecolor="#DEE2E6"))
    save_fig(fig, "fig03_qq_puntuacion.png")


def figura_generos(gen: pd.DataFrame) -> None:
    d = gen.dropna(subset=["mean"])
    freq = d["genero"].value_counts().head(15).sort_values()
    res = resumen_generos(gen, pd.read_csv(DATA_PROCESSED / "anime_clean.csv"))
    top = res.head(15).sort_values("media")

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 6.8),
                             gridspec_kw={"width_ratios": [1, 1.08]})
    ax = axes[0]
    bars = ax.barh(freq.index, freq.values, color=PALETTE["navy_soft"], height=0.66)
    for b, v in zip(bars, freq.values):
        ax.text(v + 60, b.get_y() + b.get_height() / 2, f"{v:,}".replace(",", "."),
                va="center", fontsize=8.4, color=PALETTE["navy"])
    ax.set_xlim(0, freq.max() * 1.20)
    ax.set_xlabel("Títulos con el género")
    ax.set_title("Géneros más frecuentes")
    ax.grid(axis="y", visible=False)

    ax = axes[1]
    err = np.vstack([top["media"] - top["ic95_inf"], top["ic95_sup"] - top["media"]])
    colors = [PALETTE["coral"] if v >= SCORE_THRESHOLD else PALETTE["teal"] for v in top["media"]]
    ax.barh(top["genero"], top["media"], xerr=err, color=colors, height=0.66,
            error_kw=dict(ecolor=PALETTE["gray"], lw=1, capsize=3))
    for i, (v, n) in enumerate(zip(top["media"], top["n"])):
        ax.text(v + 0.42, i, f"{v:.2f}  (n={n})", va="center", fontsize=8.2,
                color=PALETTE["navy"])
    ax.axvline(d["mean"].mean(), color=PALETTE["navy"], ls="--", lw=1.2,
               label=f"Media global ({d['mean'].mean():.2f})")
    ax.set_xlim(5.5, 8.6)
    ax.set_xlabel("Puntuación media con IC 95%")
    ax.set_title("Géneros con mayor puntuación (n ≥ 100)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.suptitle("Presencia y valoración de los géneros", fontsize=17,
                 fontweight="bold", color=PALETTE["navy"], y=1.02)
    save_fig(fig, "fig04_generos.png")


def figura_estudios(est: pd.DataFrame, df: pd.DataFrame) -> None:
    res = resumen_estudios(est, df)
    top = res.head(15).sort_values("media")
    overall = df["mean"].mean()
    fig, ax = plt.subplots(figsize=(10.8, 6.7))
    err = np.vstack([top["media"] - top["ic95_inf"], top["ic95_sup"] - top["media"]])
    norm = plt.Normalize(top["n"].min(), top["n"].max())
    colors = plt.cm.YlGnBu(norm(top["n"]))
    ax.barh(top["estudio"], top["media"], xerr=err, color=colors, height=0.68,
            edgecolor=PALETTE["navy"], linewidth=0.4,
            error_kw=dict(ecolor=PALETTE["gray"], lw=1, capsize=3))
    for i, (v, n) in enumerate(zip(top["media"], top["n"])):
        ax.text(v + 0.30, i, f"{v:.2f}  (n={n})", va="center", fontsize=8.2,
                color=PALETTE["navy"])
    ax.axvline(overall, color=PALETTE["coral"], ls="--", lw=1.4,
               label=f"Media global ({overall:.2f})")
    ax.set_xlim(5.8, 8.45)
    ax.set_xlabel("Puntuación media con IC 95%")
    ax.set_title("Estudios con mejor valoración media (n ≥ 30 títulos)")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig05_estudios.png")


def figura_temporal(anual: pd.DataFrame) -> None:
    # 2025 es el último año completo; 2026 y 2027 son parciales/futuros.
    d = anual[(anual["anio"] >= 1950) & (anual["anio"] <= 2025)].copy()
    # La línea de puntuación se restringe a años con al menos 20 títulos
    # puntuados; así se evita que los primeros años (muestras diminutas)
    # dominen visualmente la tendencia.
    line = d[d["n"] >= 20]

    fig = plt.figure(figsize=(12.6, 6.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.3, 1.1], hspace=0.09)
    ax = fig.add_subplot(gs[0])
    axb = fig.add_subplot(gs[1], sharex=ax)

    ax.fill_between(line["anio"], line["ic95_inf"], line["ic95_sup"],
                    color=PALETTE["coral"], alpha=0.14, label="IC 95%")
    ax.plot(line["anio"], line["media"], color=PALETTE["coral"], lw=2.5,
            label="Puntuación media")
    ax.axhline(line["media"].mean(), color=PALETTE["navy"], ls=":", lw=1.2,
               label="Media del periodo")
    peak = line.loc[line["media"].idxmax()]
    ax.annotate(f"Máximo: {int(peak.anio)}\n{peak.media:.2f}".replace(".", ","),
                xy=(peak.anio, peak.media), xytext=(peak.anio - 16, peak.media + 0.22),
                fontsize=8.5, color=PALETTE["navy"],
                arrowprops=dict(arrowstyle="->", color=PALETTE["gray"], lw=0.9))
    ax.set_ylim(5.4, 8.0)
    ax.set_ylabel("Puntuación media")
    ax.set_title("Evolución temporal de la valoración media")
    ax.legend(loc="upper left", ncol=3, fontsize=8.2)

    axb.bar(d["anio"], d["n"], color="#C9D3E3", width=0.82)
    axb.set_ylabel("Títulos")
    axb.set_xlabel("Año de estreno")
    axb.set_xlim(1949, 2027)
    axb.grid(axis="x", visible=False)
    save_fig(fig, "fig06_evolucion_temporal.png")


def figura_dispersion(df: pd.DataFrame) -> None:
    d = df.dropna(subset=["mean", "num_list_users"]).copy()
    d["log10_usuarios"] = np.log10(d["num_list_users"].clip(lower=1))
    top_formats = d["formato"].value_counts().head(4).index.tolist()
    d["grupo"] = np.where(d["formato"].isin(top_formats), d["formato"], "Otros")
    sample = d.sample(min(7000, len(d)), random_state=42)
    rho = stats.spearmanr(d["mean"], d["num_list_users"]).statistic

    fig, ax = plt.subplots(figsize=(10.6, 6.3))
    sns.scatterplot(data=sample, x="log10_usuarios", y="mean", hue="grupo",
                    palette=CATEGORICAL[:5], alpha=0.38, s=14, linewidth=0,
                    ax=ax, legend="brief")
    # Tendencia por regresión lineal simple sobre log10(usuarios).
    coef = np.polyfit(d["log10_usuarios"], d["mean"], 1)
    xs = np.linspace(d["log10_usuarios"].min(), d["log10_usuarios"].max(), 100)
    ax.plot(xs, np.polyval(coef, xs), color=PALETTE["navy"], lw=2.2,
            label="Tendencia lineal")
    ax.set_xlabel("Usuarios en listas (escala log₁₀)")
    ax.set_ylabel("Puntuación media")
    ax.set_title("Relación entre popularidad y valoración")
    ax.text(0.02, 0.97, f"ρ de Spearman = {rho:.2f}", transform=ax.transAxes,
            va="top", fontsize=10, color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#DEE2E6"))
    ax.legend(loc="lower right", ncol=2, fontsize=8, markerscale=1.8)
    save_fig(fig, "fig07_dispersion_popularidad.png")


def figura_heatmap(df: pd.DataFrame) -> None:
    cols = ["mean", "log_usuarios", "log_scoring", "log_episodios",
            "duracion_min", "anio", "n_generos", "n_estudios"]
    labels = ["Puntuación", "Usuarios (log)", "Puntuantes (log)", "Episodios (log)",
              "Duración", "Año", "N.º géneros", "N.º estudios"]
    corr = df[cols].corr(method="spearman")
    corr.index = labels
    corr.columns = labels
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(8.3, 7.1))
    cmap = sns.diverging_palette(230, 15, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, vmin=-1, vmax=1, center=0,
                annot=True, fmt=".2f", square=True, linewidths=1.2,
                linecolor="white", cbar_kws={"shrink": 0.72, "label": "ρ de Spearman"},
                annot_kws={"fontsize": 8.5}, ax=ax)
    ax.set_title("Mapa de correlaciones (Spearman)")
    ax.tick_params(axis="x", rotation=35)
    ax.tick_params(axis="y", rotation=0)
    save_fig(fig, "fig08_heatmap_correlaciones.png")


def figura_wordcloud(gen: pd.DataFrame) -> None:
    freq = gen.dropna(subset=["genero"])["genero"].value_counts().to_dict()
    wc = WordCloud(width=1500, height=760, background_color="white",
                   colormap="viridis", max_words=90, prefer_horizontal=0.95,
                   random_state=42, margin=4).generate_from_frequencies(freq)
    fig, ax = plt.subplots(figsize=(12.4, 6.4))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title("Nube de géneros del corpus", pad=14)
    save_fig(fig, "fig09_wordcloud_generos.png")


def figura_paralelas(df: pd.DataFrame) -> None:
    d = df.dropna(subset=["mean", "formato"]).copy()
    keep = d["formato"].value_counts().head(6).index.tolist()
    d = d[d["formato"].isin(keep)]
    med = d.groupby("formato").agg({
        "mean": "median", "log_usuarios": "median", "duracion_min": "median",
        "log_episodios": "median", "anio": "median",
    })
    med = med.rename(columns={
        "mean": "Puntuación", "log_usuarios": "Usuarios (log)",
        "duracion_min": "Duración", "log_episodios": "Episodios (log)", "anio": "Año",
    })
    z = (med - med.mean()) / med.std(ddof=0)
    fig, ax = plt.subplots(figsize=(11.6, 6.0))
    xs = np.arange(z.shape[1])
    for i, (name, row) in enumerate(z.iterrows()):
        ax.plot(xs, row.values, marker="o", lw=2, ms=5, color=CATEGORICAL[i], label=name)
    ax.set_xticks(xs)
    ax.set_xticklabels(z.columns)
    ax.set_ylabel("Valor estandarizado (z)")
    ax.set_title("Perfil multivariable por formato (medianas estandarizadas)")
    ax.axhline(0, color="#ADB5BD", lw=0.8, ls="--")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5)
    save_fig(fig, "fig10_paralelas_formatos.png")


def figura_torta(df: pd.DataFrame) -> None:
    vc = df["formato"].value_counts()
    main = vc[vc / len(df) >= 0.03]
    other = vc[vc / len(df) < 0.03].sum()
    if other:
        main["Otros"] = other
    base_colors = [PALETTE["navy"], PALETTE["coral"], PALETTE["teal"], PALETTE["gold"],
                   PALETTE["purple"], PALETTE["blue"]]
    colors = []
    j = 0
    for name in main.index:
        if name == "Otros":
            colors.append("#ADB5BD")
        else:
            colors.append(base_colors[j % len(base_colors)])
            j += 1
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    wedges, _, autotexts = ax.pie(
        main.values, labels=None,
        autopct=lambda p: f"{p:.1f}%".replace(".", ",") if p >= 5 else "",
        startangle=90, counterclock=False, colors=colors, pctdistance=0.78,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=2),
        textprops=dict(color="white", fontsize=9, fontweight="bold"))
    ax.legend(wedges, [f"{k} ({v:,})".replace(",", ".") for k, v in main.items()],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9)
    ax.set_title("Composición del corpus por formato")
    ax.text(0, 0, f"{len(df):,}\nregistros".replace(",", "."), ha="center", va="center",
            fontsize=12, color=PALETTE["navy"], fontweight="bold")
    save_fig(fig, "fig11_torta_formatos.png")


def figura_decadas(df: pd.DataFrame) -> None:
    d = df.dropna(subset=["mean", "decada"]).copy()
    d = d[(d["decada"] >= 1960) & (d["decada"] <= 2020)]
    counts = d["decada"].value_counts()
    keep = counts[counts >= 50].index
    d = d[d["decada"].isin(keep)]
    order = sorted(d["decada"].unique())
    fig, ax = plt.subplots(figsize=(11.8, 5.8))
    sns.boxplot(data=d, x="decada", y="mean", order=order, ax=ax,
                color="#DCE6F2", width=0.55,
                flierprops=dict(marker="o", markersize=2, alpha=0.18,
                                markerfacecolor=PALETTE["gray"], markeredgecolor="none"),
                medianprops=dict(color=PALETTE["coral"], lw=2))
    means = d.groupby("decada")["mean"].mean().reindex(order)
    ax.plot(range(len(order)), means.values, color=PALETTE["navy"], marker="D",
            ms=5, lw=1.6, label="Media")
    for i, dec in enumerate(order):
        ax.text(i, 9.55, f"n={(d['decada'] == dec).sum():,}".replace(",", "."),
                ha="center", fontsize=8, color=PALETTE["gray"])
    ax.set_ylim(1.5, 9.85)
    ax.set_xlabel("Década de estreno")
    ax.set_ylabel("Puntuación media")
    ax.set_title("Distribución de la puntuación por década")
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "fig12_decadas.png")


def main() -> None:
    set_style()
    df = pd.read_csv(DATA_PROCESSED / "anime_clean.csv")
    gen = pd.read_csv(DATA_PROCESSED / "anime_generos.csv")
    est = pd.read_csv(DATA_PROCESSED / "anime_estudios.csv")

    res = resumen_numerico(df)
    frec = frecuencias(df)
    genres = resumen_generos(gen, df)
    studios = resumen_estudios(est, df)
    anual = resumen_anual(df)
    top_titulos = (
        df.dropna(subset=["mean"])
        .query("num_list_users >= 100000")
        .sort_values(["mean", "num_list_users"], ascending=False)
        .head(15)[["title", "mean", "num_list_users", "num_episodes",
                   "formato", "anio", "genero_principal", "estudio_principal"]]
        .rename(columns={
            "title": "título", "mean": "puntuación", "num_list_users": "usuarios",
            "num_episodes": "episodios", "formato": "formato", "anio": "año",
            "genero_principal": "género principal", "estudio_principal": "estudio principal",
        })
    )

    save_table(res, "tab01_resumen_numerico.csv")
    save_table(frec, "tab02_frecuencias.csv")
    save_table(genres, "tab03_generos.csv")
    save_table(studios, "tab04_estudios.csv")
    save_table(anual, "tab05_anual.csv")
    save_table(top_titulos, "tab06_top_titulos.csv")

    figura_distribucion(df, res)
    figura_cajas_formato(df)
    figura_qq(df)
    figura_generos(gen)
    figura_estudios(est, df)
    figura_temporal(anual)
    figura_dispersion(df)
    figura_heatmap(df)
    figura_wordcloud(gen)
    figura_paralelas(df)
    figura_torta(df)
    figura_decadas(df)

    # Contraste descriptivo básico de normalidad y concentración.
    s = df["mean"].dropna()
    dag = stats.normaltest(s)
    shapiro = stats.shapiro(s.sample(5000, random_state=42))
    top10_share = df["num_list_users"].nlargest(int(len(df) * 0.10)).sum() / df["num_list_users"].sum()
    anual_valida = anual[(anual["anio"] >= 1950) & (anual["anio"] <= 2025) & (anual["n"] >= 20)]

    payload = {
        "n_total": int(len(df)),
        "n_puntuados": int(s.size),
        "media": float(s.mean()),
        "mediana": float(s.median()),
        "desv_est": float(s.std(ddof=1)),
        "cv": float(s.std(ddof=1) / s.mean() * 100),
        "sesgo": float(s.skew()),
        "curtosis": float(s.kurt()),
        "min": float(s.min()),
        "max": float(s.max()),
        "q1": float(s.quantile(.25)),
        "q3": float(s.quantile(.75)),
        "iqr": float(s.quantile(.75) - s.quantile(.25)),
        "normalidad_dagostino_p": float(dag.pvalue),
        "normalidad_shapiro_p": float(shapiro.pvalue),
        "top10_usuarios_share": float(top10_share * 100),
        "n_generos": int(gen["genero"].nunique()),
        "n_estudios": int(est["estudio"].nunique()),
        "top_genero": str(gen["genero"].value_counts().index[0]),
        "top_genero_n": int(gen["genero"].value_counts().iloc[0]),
        "mejor_genero": str(genres.iloc[0]["genero"]),
        "mejor_genero_media": float(genres.iloc[0]["media"]),
        "mejor_estudio": str(studios.iloc[0]["estudio"]),
        "mejor_estudio_media": float(studios.iloc[0]["media"]),
        "formato_top_media": str(df.groupby("formato")["mean"].mean().idxmax()),
        "formato_top_valor": float(df.groupby("formato")["mean"].mean().max()),
        "anio_pico": int(anual_valida.loc[anual_valida["media"].idxmax(), "anio"]),
        "anio_pico_media": float(anual_valida["media"].max()),
        "top_titulos": top_titulos.head(5).to_dict(orient="records"),
    }
    save_json(payload, "descriptivo.json")

    print("\nAnálisis descriptivo")
    print(f"  Puntuación: media={s.mean():.3f}, mediana={s.median():.3f}, "
          f"DE={s.std(ddof=1):.3f}, CV={s.std(ddof=1)/s.mean()*100:.2f}%")
    print(f"  Normalidad D'Agostino p={dag.pvalue:.2e} | Shapiro p={shapiro.pvalue:.2e}")
    print(f"  Mejor género (n>=100): {genres.iloc[0]['genero']} ({genres.iloc[0]['media']:.3f})")
    print(f"  Mejor estudio (n>=30): {studios.iloc[0]['estudio']} ({studios.iloc[0]['media']:.3f})")


if __name__ == "__main__":
    main()
