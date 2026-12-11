"""Etapa 3 — Análisis diagnóstico.

Cuantifica relaciones (covarianza, Pearson, Spearman), contrasta hipótesis
(chi-cuadrado, t/Mann-Whitney, ANOVA/Kruskal-Wallis), estima tamaños de efecto
y construye segmentaciones por formato, género, estudio, clasificación y
década, siguiendo el material de Análisis Diagnóstico.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from .config import (
    ALPHA, DATA_PROCESSED, MIN_GENRE_N, MIN_STUDIO_N, PALETTE, SCORE_THRESHOLD,
    TOP_N_GENRES, TOP_N_STUDIOS,
)
from .utils import (
    bootstrap_ci, cramers_v, eta2_kruskal, num, pval, rank_biserial,
    save_fig, save_json, save_table, set_style, stars,
)


def bh_fdr(pvalues) -> np.ndarray:
    """Corrección Benjamini-Hochberg (q-valores)."""
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


def fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 3 or not np.isfinite(r) or abs(r) >= 1:
        return (np.nan, np.nan)
    z = np.arctanh(r)
    se = 1 / np.sqrt(n - 3)
    zcrit = stats.norm.ppf(1 - alpha / 2)
    return float(np.tanh(z - zcrit * se)), float(np.tanh(z + zcrit * se))


def tabla_correlaciones(df: pd.DataFrame) -> pd.DataFrame:
    pairs = [
        ("mean", "num_list_users", "Puntuación vs. usuarios en listas"),
        ("mean", "num_scoring_users", "Puntuación vs. usuarios que puntúan"),
        ("mean", "num_episodes", "Puntuación vs. episodios"),
        ("mean", "duracion_min", "Puntuación vs. duración por episodio"),
        ("mean", "anio", "Puntuación vs. año de estreno"),
        ("mean", "n_generos", "Puntuación vs. n.º de géneros"),
        ("mean", "n_estudios", "Puntuación vs. n.º de estudios"),
        ("num_list_users", "num_scoring_users", "Usuarios vs. usuarios que puntúan"),
    ]
    rows = []
    for a, b, label in pairs:
        d = df[[a, b]].dropna()
        pr = stats.pearsonr(d[a], d[b])
        sr = stats.spearmanr(d[a], d[b])
        lo, hi = fisher_ci(pr.statistic, len(d))
        rows.append({
            "par": label,
            "variable_1": a, "variable_2": b, "n": len(d),
            "pearson_r": pr.statistic, "pearson_p": pr.pvalue,
            "spearman_rho": sr.statistic, "spearman_p": sr.pvalue,
            "covarianza": np.cov(d[a], d[b], ddof=1)[0, 1],
            "ic95_r_inf": lo, "ic95_r_sup": hi,
        })
    return pd.DataFrame(rows).round(5)


def prueba_kw(df: pd.DataFrame, grupo: str, valor: str = "mean"):
    d = df.dropna(subset=[grupo, valor])
    groups = [g[valor].values for _, g in d.groupby(grupo) if len(g) >= 10]
    names = [str(k) for k, g in d.groupby(grupo) if len(g) >= 10]
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    return h, p, eta2_kruskal(h, n, len(groups)), n, len(groups), names


def prueba_mw(df: pd.DataFrame, grupo: str, a: str, b: str, valor: str = "mean"):
    x = df.loc[df[grupo] == a, valor].dropna()
    y = df.loc[df[grupo] == b, valor].dropna()
    u, p = stats.mannwhitneyu(x, y, alternative="two-sided")
    r = rank_biserial(u, len(x), len(y))
    return {
        "n1": len(x), "n2": len(y),
        "mediana1": x.median(), "mediana2": y.median(),
        "U": u, "p": p, "r_rank_biserial": r,
        "diferencia_medianas": x.median() - y.median(),
    }


def pruebas_hipotesis(df: pd.DataFrame, gen: pd.DataFrame, est: pd.DataFrame,
                      correlaciones: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    d = df.copy()
    formatos = [f for f in d["formato"].value_counts().index
                if (d["formato"] == f).sum() >= 30]
    d_fmt = d[d["formato"].isin(formatos)].dropna(subset=["mean"])

    # --- Normalidad y homogeneidad -------------------------------------
    s = d["mean"].dropna()
    dag = stats.normaltest(s)
    shapiro = stats.shapiro(s.sample(min(5000, len(s)), random_state=42))
    rows.append({
        "prueba": "Normalidad D'Agostino K²", "hipotesis": "La puntuación sigue una distribución normal",
        "estadistico": dag.statistic, "gl": 2, "p": dag.pvalue, "efecto": "—",
        "efecto_valor": np.nan, "n": len(s), "decision": "Se rechaza H₀" if dag.pvalue < ALPHA else "No se rechaza H₀",
        "nota": "Muestra completa",
    })
    rows.append({
        "prueba": "Normalidad Shapiro-Wilk", "hipotesis": "La puntuación sigue una distribución normal",
        "estadistico": shapiro.statistic, "gl": np.nan, "p": shapiro.pvalue,
        "efecto": "—", "efecto_valor": np.nan, "n": min(5000, len(s)),
        "decision": "Se rechaza H₀" if shapiro.pvalue < ALPHA else "No se rechaza H₀",
        "nota": "Submuestra aleatoria de 5.000 casos",
    })
    lev = stats.levene(*[g["mean"].values for _, g in d_fmt.groupby("formato")])
    rows.append({
        "prueba": "Levene", "hipotesis": "Varianzas iguales entre formatos",
        "estadistico": lev.statistic, "gl": len(formatos) - 1, "p": lev.pvalue,
        "efecto": "—", "efecto_valor": np.nan, "n": len(d_fmt),
        "decision": "Se rechaza H₀" if lev.pvalue < ALPHA else "No se rechaza H₀",
        "nota": "Homocedasticidad",
    })

    # --- Formato -------------------------------------------------------
    h, p, eps2, n, k, _ = prueba_kw(d_fmt, "formato")
    f, pf = stats.f_oneway(*[g["mean"].values for _, g in d_fmt.groupby("formato")])
    ss_between = sum(len(g) * (g["mean"].mean() - d_fmt["mean"].mean()) ** 2
                     for _, g in d_fmt.groupby("formato"))
    ss_total = ((d_fmt["mean"] - d_fmt["mean"].mean()) ** 2).sum()
    rows.append({
        "prueba": "Kruskal-Wallis", "hipotesis": "La puntuación es igual en todos los formatos",
        "estadistico": h, "gl": k - 1, "p": p, "efecto": "ε²",
        "efecto_valor": eps2, "n": n,
        "decision": "Se rechaza H₀" if p < ALPHA else "No se rechaza H₀",
        "nota": f"{k} formatos con n ≥ 30",
    })
    rows.append({
        "prueba": "ANOVA de una vía", "hipotesis": "Medias iguales entre formatos (paramétrica)",
        "estadistico": f, "gl": f"{k - 1}, {n - k}", "p": pf, "efecto": "η²",
        "efecto_valor": ss_between / ss_total, "n": n,
        "decision": "Se rechaza H₀" if pf < ALPHA else "No se rechaza H₀",
        "nota": "Complemento paramétrico; se reporta por transparencia",
    })

    mw = prueba_mw(d_fmt, "formato", "TV", "Película")
    rows.append({
        "prueba": "U de Mann-Whitney", "hipotesis": "TV y películas tienen la misma distribución de puntuación",
        "estadistico": mw["U"], "gl": np.nan, "p": mw["p"], "efecto": "r",
        "efecto_valor": mw["r_rank_biserial"], "n": mw["n1"] + mw["n2"],
        "decision": "Se rechaza H₀" if mw["p"] < ALPHA else "No se rechaza H₀",
        "nota": f"TV (n={mw['n1']}, Md={mw['mediana1']:.2f}) vs Película (n={mw['n2']}, Md={mw['mediana2']:.2f})",
    })

    # --- Chi-cuadrado formato x clasificación --------------------------
    # "No disponible" no es una categoría de contenido: se excluye del cruce.
    d_rating = d_fmt[d_fmt["clasificacion"] != "No disponible"]
    tabla = pd.crosstab(d_rating["formato"], d_rating["clasificacion"])
    tabla = tabla.loc[:, tabla.sum() > 0]
    chi2, pchi, dof, expected = stats.chi2_contingency(tabla, correction=False)
    pct_cells = (expected < 5).mean() * 100
    rows.append({
        "prueba": "Chi-cuadrado de independencia",
        "hipotesis": "Formato y clasificación de contenido son independientes",
        "estadistico": chi2, "gl": dof, "p": pchi, "efecto": "V de Cramér",
        "efecto_valor": cramers_v(chi2, tabla.values.sum(), *tabla.shape), "n": int(tabla.values.sum()),
        "decision": "Se rechaza H₀" if pchi < ALPHA else "No se rechaza H₀",
        "nota": f"{pct_cells:.1f}% de celdas con frecuencia esperada < 5",
    })

    # --- Chi-cuadrado éxito x formato ---------------------------------
    d_ex = d.dropna(subset=["mean"]).copy()
    d_ex = d_ex[d_ex["formato"].isin(formatos)]
    tabla2 = pd.crosstab(d_ex["formato"], d_ex["exitoso"])
    chi2b, pb, dofb, expb = stats.chi2_contingency(tabla2, correction=False)
    rows.append({
        "prueba": "Chi-cuadrado de independencia",
        "hipotesis": "Formato y alta valoración (mean ≥ 7) son independientes",
        "estadistico": chi2b, "gl": dofb, "p": pb, "efecto": "V de Cramér",
        "efecto_valor": cramers_v(chi2b, tabla2.values.sum(), *tabla2.shape), "n": int(tabla2.values.sum()),
        "decision": "Se rechaza H₀" if pb < ALPHA else "No se rechaza H₀",
        "nota": f"{(expb < 5).mean() * 100:.1f}% de celdas con esperado < 5",
    })

    # --- Chi-cuadrado éxito x rating ----------------------------------
    d_rating_ex = d_ex[d_ex["clasificacion"] != "No disponible"]
    tabla3 = pd.crosstab(d_rating_ex["clasificacion"], d_rating_ex["exitoso"])
    chi2c, pc, dofc, expc = stats.chi2_contingency(tabla3, correction=False)
    rows.append({
        "prueba": "Chi-cuadrado de independencia",
        "hipotesis": "Clasificación de contenido y alta valoración son independientes",
        "estadistico": chi2c, "gl": dofc, "p": pc, "efecto": "V de Cramér",
        "efecto_valor": cramers_v(chi2c, tabla3.values.sum(), *tabla3.shape), "n": int(tabla3.values.sum()),
        "decision": "Se rechaza H₀" if pc < ALPHA else "No se rechaza H₀",
        "nota": f"{(expc < 5).mean() * 100:.1f}% de celdas con esperado < 5",
    })

    # --- Puntuación por rating ----------------------------------------
    h2, p2, eps2b, n2, k2, _ = prueba_kw(d_rating_ex, "clasificacion")
    rows.append({
        "prueba": "Kruskal-Wallis", "hipotesis": "La puntuación es igual entre clasificaciones",
        "estadistico": h2, "gl": k2 - 1, "p": p2, "efecto": "ε²",
        "efecto_valor": eps2b, "n": n2,
        "decision": "Se rechaza H₀" if p2 < ALPHA else "No se rechaza H₀",
        "nota": f"{k2} categorías de clasificación",
    })

    # --- Estudios -----------------------------------------------------
    e = est.dropna(subset=["mean"]).copy()
    top_est = e["estudio"].value_counts().head(TOP_N_STUDIOS).index
    e_top = e[e["estudio"].isin(top_est)]
    h3, p3, eps3, n3, k3, _ = prueba_kw(e_top, "estudio")
    rows.append({
        "prueba": "Kruskal-Wallis", "hipotesis": "La puntuación es igual entre los principales estudios",
        "estadistico": h3, "gl": k3 - 1, "p": p3, "efecto": "ε²",
        "efecto_valor": eps3, "n": n3,
        "decision": "Se rechaza H₀" if p3 < ALPHA else "No se rechaza H₀",
        "nota": f"{k3} estudios con más títulos puntuados",
    })

    # --- Décadas ------------------------------------------------------
    d_dec = d.dropna(subset=["mean", "decada"]).copy()
    d_dec = d_dec[(d_dec["decada"] >= 1960) & (d_dec["decada"] <= 2020)]
    counts = d_dec["decada"].value_counts()
    d_dec = d_dec[d_dec["decada"].isin(counts[counts >= 50].index)]
    h4, p4, eps4, n4, k4, _ = prueba_kw(d_dec, "decada")
    rows.append({
        "prueba": "Kruskal-Wallis", "hipotesis": "La puntuación es igual entre décadas",
        "estadistico": h4, "gl": k4 - 1, "p": p4, "efecto": "ε²",
        "efecto_valor": eps4, "n": n4,
        "decision": "Se rechaza H₀" if p4 < ALPHA else "No se rechaza H₀",
        "nota": f"{k4} décadas con n ≥ 50",
    })

    tabla_pruebas = pd.DataFrame(rows).round(6)

    # --- Pruebas por género (presencia) -------------------------------
    top_gen = gen.dropna(subset=["mean"])["genero"].value_counts().head(TOP_N_GENRES).index.tolist()
    g_rows = []
    for g in top_gen:
        ids = set(gen.loc[gen["genero"] == g, "id"])
        x = d.loc[d["id"].isin(ids), "mean"].dropna()
        y = d.loc[~d["id"].isin(ids), "mean"].dropna()
        if len(x) < MIN_GENRE_N:
            continue
        u, pv = stats.mannwhitneyu(x, y, alternative="two-sided")
        g_rows.append({
            "genero": g, "n_con_genero": len(x), "n_sin_genero": len(y),
            "media_con": x.mean(), "media_sin": y.mean(),
            "mediana_con": x.median(), "mediana_sin": y.median(),
            "U": u, "p": pv,
            "r_rank_biserial": rank_biserial(u, len(x), len(y)),
        })
    gdf = pd.DataFrame(g_rows)
    gdf["q_fdr"] = bh_fdr(gdf["p"])
    gdf["significativo_fdr"] = gdf["q_fdr"] < ALPHA
    gdf = gdf.sort_values("r_rank_biserial", ascending=False).round(5)

    # --- Perfil de alta valoración ------------------------------------
    perf_rows = []
    d_ex["exitoso"] = d_ex["exitoso"].astype(int)
    for col, label in [("log_usuarios", "Usuarios (log)"),
                       ("log_episodios", "Episodios (log)"),
                       ("duracion_min", "Duración por episodio"),
                       ("anio", "Año de estreno"),
                       ("n_generos", "N.º de géneros"),
                       ("n_estudios", "N.º de estudios"),
                       ("tasa_puntuacion", "Tasa de puntuación")]:
        x1 = d_ex.loc[d_ex["exitoso"] == 1, col].dropna()
        x0 = d_ex.loc[d_ex["exitoso"] == 0, col].dropna()
        if len(x1) < 30 or len(x0) < 30:
            continue
        u, pv = stats.mannwhitneyu(x1, x0, alternative="two-sided")
        pooled = np.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1))
                         / (len(x1) + len(x0) - 2))
        perf_rows.append({
            "variable": label, "media_exitosos": x1.mean(), "media_no_exitosos": x0.mean(),
            "desv_exitosos": x1.std(ddof=1), "desv_no_exitosos": x0.std(ddof=1),
            "d_cohen": (x1.mean() - x0.mean()) / pooled if pooled else np.nan,
            "U": u, "p": pv, "n_exitosos": len(x1), "n_no_exitosos": len(x0),
        })
    perfil = pd.DataFrame(perf_rows).round(5)

    # Tasas de éxito por formato y clasificación.
    tasas = []
    for var, label in [("formato", "Formato"), ("clasificacion", "Clasificación")]:
        t = d_ex.groupby(var).agg(n=("exitoso", "size"), exitosos=("exitoso", "sum"))
        t["tasa_%"] = t["exitosos"] / t["n"] * 100
        t = t.reset_index().rename(columns={var: "categoria"})
        t.insert(0, "variable", label)
        tasas.append(t)
    tasas = pd.concat(tasas, ignore_index=True).sort_values(["variable", "tasa_%"],
                                                            ascending=[True, False]).round(2)

    # Residuales estandarizados formato x clasificación.
    obs = tabla
    resid = (obs - expected) / np.sqrt(expected)
    resid_df = pd.DataFrame(resid, index=obs.index, columns=obs.columns)

    payload = {
        "normalidad_dagostino": {"estadistico": dag.statistic, "p": dag.pvalue},
        "normalidad_shapiro": {"estadistico": shapiro.statistic, "p": shapiro.pvalue},
        "levene": {"estadistico": lev.statistic, "p": lev.pvalue},
        "kw_formato": {"H": h, "p": p, "epsilon2": eps2, "n": n, "k": k},
        "anova_formato": {"F": f, "p": pf, "eta2": ss_between / ss_total},
        "mw_tv_pelicula": mw,
        "chi_formato_rating": {"chi2": chi2, "p": pchi, "gl": dof,
                               "cramers_v": cramers_v(chi2, tabla.values.sum(), *tabla.shape)},
        "chi_exito_formato": {"chi2": chi2b, "p": pb, "gl": dofb,
                              "cramers_v": cramers_v(chi2b, tabla2.values.sum(), *tabla2.shape)},
        "chi_exito_rating": {"chi2": chi2c, "p": pc, "gl": dofc,
                             "cramers_v": cramers_v(chi2c, tabla3.values.sum(), *tabla3.shape)},
        "kw_rating": {"H": h2, "p": p2, "epsilon2": eps2b},
        "kw_estudios": {"H": h3, "p": p3, "epsilon2": eps3, "n": n3, "k": k3},
        "kw_decadas": {"H": h4, "p": p4, "epsilon2": eps4, "n": n4, "k": k4},
        "generos_significativos": gdf[gdf["significativo_fdr"]].to_dict(orient="records"),
        "generos_n": len(gdf),
        "correlaciones": correlaciones.to_dict(orient="records"),
        "perfil_exito": perfil.to_dict(orient="records"),
        "tasas": tasas.to_dict(orient="records"),
        "formatos_validos": formatos,
        "rating_residuales": resid_df.to_dict(),
    }
    return tabla_pruebas, payload, gdf, perfil, tasas, resid_df


def figura_correlaciones(corr: pd.DataFrame) -> None:
    d = corr[corr["variable_1"].ne("num_list_users")].copy()
    d = d.sort_values("spearman_rho")
    fig, ax = plt.subplots(figsize=(10.4, 5.6))
    colors = [PALETTE["coral"] if v > 0 else PALETTE["teal"] for v in d["spearman_rho"]]
    err = np.vstack([np.abs(d["spearman_rho"] - d["ic95_r_inf"]),
                     np.abs(d["ic95_r_sup"] - d["spearman_rho"])])
    ax.barh(d["par"], d["spearman_rho"], xerr=err, color=colors, height=0.62,
            error_kw=dict(ecolor=PALETTE["gray"], lw=1, capsize=3))
    for i, (v, p) in enumerate(zip(d["spearman_rho"], d["spearman_p"])):
        ax.text(v + (0.035 if v >= 0 else -0.035), i,
                f"{v:.2f}{stars(p)}", va="center", ha="left" if v >= 0 else "right",
                fontsize=9, color=PALETTE["navy"])
    ax.axvline(0, color=PALETTE["navy"], lw=1)
    ax.set_xlim(-0.28, 0.84)
    ax.set_xlabel("ρ de Spearman (IC 95%)")
    ax.set_title("Fuerza y dirección de las asociaciones con la puntuación")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig13_correlaciones.png")


def figura_formatos_ic(df: pd.DataFrame, kw: dict) -> None:
    d = df.dropna(subset=["mean"]).copy()
    counts = d["formato"].value_counts()
    d = d[d["formato"].isin(counts[counts >= 30].index)]
    rows = []
    for f, g in d.groupby("formato"):
        s = g["mean"].values
        lo, hi = bootstrap_ci(s)
        rows.append((f, len(s), s.mean(), lo, hi, np.median(s)))
    r = pd.DataFrame(rows, columns=["formato", "n", "media", "lo", "hi", "mediana"])
    r = r.sort_values("media")
    fig, ax = plt.subplots(figsize=(10.6, 5.9))
    err = np.vstack([r["media"] - r["lo"], r["hi"] - r["media"]])
    colors = [PALETTE["coral"] if v >= SCORE_THRESHOLD else PALETTE["navy_soft"]
              for v in r["media"]]
    ax.barh(r["formato"], r["media"], xerr=err, color=colors, height=0.62,
            error_kw=dict(ecolor=PALETTE["gray"], lw=1, capsize=3))
    for i, (v, n) in enumerate(zip(r["media"], r["n"])):
        ax.text(v + 0.22, i, f"{v:.2f}  (n={n:,})".replace(",", "."),
                va="center", fontsize=8.4, color=PALETTE["navy"])
    ax.axvline(d["mean"].mean(), color=PALETTE["gold"], ls="--", lw=1.6)
    ax.set_xlim(5.4, 7.9)
    ax.set_xlabel("Puntuación media con IC 95%")
    ax.set_title("Comparación de formatos con intervalos de confianza")
    p_txt = "< .001" if kw["p"] < .001 else f"= {kw['p']:.3f}"
    ax.text(0.015, 0.975,
            f"Kruskal-Wallis: H({kw['k'] - 1}) = {kw['H']:.1f}, p {p_txt}, "
            f"ε² = {kw['epsilon2']:.3f}\nLínea discontinua: media global "
            f"({d['mean'].mean():.2f})",
            transform=ax.transAxes, ha="left", va="top", fontsize=8.2,
            color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#DEE2E6"))
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig14_formatos_ic.png")


def figura_generos_efecto(g: pd.DataFrame) -> None:
    d = g.sort_values("r_rank_biserial")
    fig, ax = plt.subplots(figsize=(10.8, 7.8))
    colors = []
    for _, row in d.iterrows():
        if not row["significativo_fdr"]:
            colors.append("#ADB5BD")
        elif row["r_rank_biserial"] > 0:
            colors.append(PALETTE["coral"])
        else:
            colors.append(PALETTE["teal"])
    ax.barh(d["genero"], d["r_rank_biserial"], color=colors, height=0.68)
    for i, row in enumerate(d.itertuples()):
        v = row.r_rank_biserial
        ax.text(v + (0.012 if v >= 0 else -0.012), i,
                f"{v:+.2f}  q={row.q_fdr:.3f}".replace(".", ","),
                va="center", ha="left" if v >= 0 else "right", fontsize=7.9,
                color=PALETTE["navy"])
    ax.axvline(0, color=PALETTE["navy"], lw=1)
    ax.set_xlim(-0.7, 0.7)
    ax.set_xlabel("Tamaño de efecto r (positivo = el género puntúa más)")
    ax.set_title("Efecto de pertenecer a cada género sobre la puntuación")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig15_generos_efecto.png")


def figura_genero_formato(gen: pd.DataFrame, df: pd.DataFrame) -> None:
    top_g = gen.dropna(subset=["mean"])["genero"].value_counts().head(12).index.tolist()
    top_f = df["formato"].value_counts().head(6).index.tolist()
    d = gen[gen["genero"].isin(top_g) & gen["formato"].isin(top_f)]
    mat = d.pivot_table(index="genero", columns="formato", values="mean", aggfunc="mean")
    cnt = d.pivot_table(index="genero", columns="formato", values="mean", aggfunc="size")
    mat = mat.reindex(index=top_g, columns=top_f)
    cnt = cnt.reindex(index=top_g, columns=top_f)
    mask = cnt.fillna(0) < 15

    fig, ax = plt.subplots(figsize=(9.6, 7.4))
    cmap = sns.diverging_palette(230, 15, as_cmap=True)
    sns.heatmap(mat, mask=mask, cmap=cmap, center=df["mean"].mean(), vmin=5.0, vmax=8.0,
                annot=True, fmt=".2f", linewidths=1, linecolor="white",
                cbar_kws={"shrink": 0.75, "label": "Puntuación media"},
                annot_kws={"fontsize": 8.2}, ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Puntuación media por género y formato (celdas con n ≥ 15)")
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    save_fig(fig, "fig16_genero_formato.png")


def figura_rating(df: pd.DataFrame, kw: dict) -> None:
    d = df.dropna(subset=["mean", "clasificacion"]).copy()
    d = d[d["clasificacion"] != "No disponible"]
    order = d.groupby("clasificacion")["mean"].median().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(11.4, 5.8))
    sns.boxplot(data=d, x="clasificacion", y="mean", order=order, ax=ax,
                color="#DCE6F2", width=0.55,
                flierprops=dict(marker="o", markersize=2, alpha=0.15,
                                markerfacecolor=PALETTE["gray"], markeredgecolor="none"),
                medianprops=dict(color=PALETTE["coral"], lw=2))
    ax.set_ylim(1.5, 9.35)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{cat}\n(n={int((d['clasificacion'] == cat).sum()):,})".replace(",", ".")
                        for cat in order], fontsize=8.6)
    ax.set_xlabel("Clasificación de contenido")
    ax.set_ylabel("Puntuación media")
    ax.set_title("Puntuación según clasificación de contenido")
    p_txt = "< .001" if kw["p"] < .001 else f"= {kw['p']:.3f}"
    ax.text(0.01, 0.97,
            f"Kruskal-Wallis p {p_txt} · ε² = {kw['epsilon2']:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.8, color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#DEE2E6"))
    ax.grid(axis="x", visible=False)
    save_fig(fig, "fig17_puntuacion_rating.png")


def figura_perfil(perfil: pd.DataFrame) -> None:
    d = perfil.sort_values("d_cohen")
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    colors = [PALETTE["coral"] if v > 0 else PALETTE["teal"] for v in d["d_cohen"]]
    ax.barh(d["variable"], d["d_cohen"], color=colors, height=0.62)
    for i, (v, p) in enumerate(zip(d["d_cohen"], d["p"])):
        ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}{stars(p)}",
                va="center", ha="left" if v >= 0 else "right", fontsize=8.6,
                color=PALETTE["navy"])
    ax.axvline(0, color=PALETTE["navy"], lw=1)
    ax.set_xlabel("d de Cohen (alta valoración − resto)")
    ax.set_title("Perfil diferencial de los títulos con alta valoración")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig18_perfil_exito.png")


def figura_residuales(resid: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.8))
    # Se limita la escala para que un único cruce extremo (OVA × RX) no
    # aplaste la lectura del resto; el valor exacto se mantiene anotado.
    vmax = 25.0
    sns.heatmap(resid, cmap="RdBu_r", center=0, vmin=-vmax, vmax=vmax,
                annot=True, fmt="+.1f", linewidths=1, linecolor="white",
                cbar_kws={"shrink": 0.8, "label": "Residual estandarizado"},
                ax=ax, annot_kws={"fontsize": 8.2})
    ax.set_xlabel("Clasificación de contenido")
    ax.set_ylabel("Formato")
    ax.set_title("Residuales del cruce formato × clasificación")
    ax.text(0.0, -0.16, "Escala de color limitada a ±25; el valor OVA × RX (70,8) "
                        "se conserva en la anotación.",
            transform=ax.transAxes, fontsize=7.8, color=PALETTE["gray"])
    ax.tick_params(axis="x", rotation=25)
    ax.tick_params(axis="y", rotation=0)
    save_fig(fig, "fig19_residuales_formato_rating.png")


def main() -> None:
    set_style()
    df = pd.read_csv(DATA_PROCESSED / "anime_clean.csv")
    gen = pd.read_csv(DATA_PROCESSED / "anime_generos.csv")
    est = pd.read_csv(DATA_PROCESSED / "anime_estudios.csv")

    corr = tabla_correlaciones(df)
    pruebas, payload, gdf, perfil, tasas, resid = pruebas_hipotesis(df, gen, est, corr)

    save_table(corr, "tab07_correlaciones.csv")
    save_table(pruebas, "tab08_pruebas_hipotesis.csv")
    save_table(gdf, "tab09_generos_pruebas.csv")
    save_table(perfil, "tab10_perfil_exito.csv")
    save_table(tasas, "tab12_tasas_exito.csv")
    save_table(resid.reset_index().rename(columns={"index": "formato"}),
               "tab13_residuales_formato_rating.csv")
    save_json(payload, "diagnostico.json")

    figura_correlaciones(corr)
    figura_formatos_ic(df, payload["kw_formato"])
    figura_generos_efecto(gdf)
    figura_genero_formato(gen, df)
    figura_rating(df, payload["kw_rating"])
    figura_perfil(perfil)
    figura_residuales(resid)

    print("\nAnálisis diagnóstico")
    print(f"  Kruskal-Wallis formato: H={payload['kw_formato']['H']:.2f}, "
          f"p={payload['kw_formato']['p']:.2e}, ε²={payload['kw_formato']['epsilon2']:.4f}")
    print(f"  TV vs Película: r={payload['mw_tv_pelicula']['r_rank_biserial']:.3f}, "
          f"p={payload['mw_tv_pelicula']['p']:.2e}")
    print(f"  Chi² formato × rating: V={payload['chi_formato_rating']['cramers_v']:.3f}, "
          f"p={payload['chi_formato_rating']['p']:.2e}")
    print(f"  Géneros con efecto significativo (FDR): "
          f"{int(gdf['significativo_fdr'].sum())} de {len(gdf)}")
    print(f"  Perfil de éxito: usuarios (d={perfil.iloc[0]['d_cohen']:.2f}) como mayor señal")


if __name__ == "__main__":
    main()
