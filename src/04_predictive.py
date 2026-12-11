"""Etapa 4 — Análisis predictivo.

Incluye:
- Regresión lineal/múltiple y modelos de ensemble para explicar la puntuación.
- Clasificación (regresión logística, Naive Bayes, árbol y bosque aleatorio)
  con matriz de confusión, exactitud, precisión, sensibilidad, especificidad,
  F1 y AUC-ROC.
- Agrupamiento K-means con distancia euclidiana, codo, silueta y PCA.
- Reglas de asociación sobre géneros.
Se respeta la partición 80/20 y la validación cruzada de 5 pliegues.
"""
from __future__ import annotations

import re
import unicodedata
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from mlxtend.frequent_patterns import apriori, association_rules
from scipy import stats
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score, auc, confusion_matrix, f1_score, mean_absolute_error,
    mean_squared_error, precision_score, recall_score, r2_score, roc_auc_score,
    roc_curve, silhouette_score,
)
from sklearn.model_selection import (
    KFold, StratifiedKFold, cross_validate, train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
import statsmodels.api as sm

from .config import (
    ALPHA, CV_FOLDS, DATA_PROCESSED, FIGURES, PALETTE, RANDOM_STATE,
    SCORE_THRESHOLD, TABLES, TEST_SIZE, TOP_N_GENRES, TOP_N_STUDIOS,
)
from .utils import (
    num, pval, save_fig, save_json, save_table, set_style, stars, vif_table,
)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# Construcción de variables
# ---------------------------------------------------------------------------
def slug(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")


def construir_features(df: pd.DataFrame, gen: pd.DataFrame, est: pd.DataFrame):
    d = df.dropna(subset=["mean"]).copy().reset_index(drop=True)
    d["anio_c"] = d["anio"] - 2000
    d["tasa_ausente"] = d["tasa_puntuacion"].isna().astype(int)
    d["duracion_min"] = d["duracion_min"].fillna(d["duracion_min"].median())
    d["tasa_puntuacion"] = d["tasa_puntuacion"].fillna(d["tasa_puntuacion"].median())
    d["episodios_cero"] = (d["num_episodes"].fillna(0) == 0).astype(int)
    d["estudio_ausente"] = (d["n_estudios"] == 0).astype(int)
    d["genero_ausente"] = (d["n_generos"] == 0).astype(int)

    top_genres = gen.dropna(subset=["mean"])["genero"].value_counts().head(TOP_N_GENRES).index.tolist()
    top_studios = est.dropna(subset=["mean"])["estudio"].value_counts().head(TOP_N_STUDIOS).index.tolist()

    genre_ids = {g: set(gen.loc[gen["genero"] == g, "id"]) for g in top_genres}
    studio_ids = {s: set(est.loc[est["estudio"] == s, "id"]) for s in top_studios}
    for g in top_genres:
        d[f"gen_{slug(g)}"] = d["id"].isin(genre_ids[g]).astype(int)
    for s in top_studios:
        d[f"est_{slug(s)}"] = d["id"].isin(studio_ids[s]).astype(int)

    # "tasa_ausente" es constante (= 0) en el subconjunto con puntuación: todos
    # los títulos puntuados tienen al menos un usuario. Se omite para evitar una
    # columna nula en el diseño y un número de condición artificialmente alto.
    num_cols = [
        "log_usuarios", "tasa_puntuacion", "log_episodios", "duracion_min",
        "anio_c", "n_generos", "n_estudios", "duracion_desconocida",
        "episodios_cero", "estudio_ausente", "genero_ausente",
    ]
    cat_cols = ["formato", "clasificacion", "estado"]
    bin_cols = [c for c in d.columns if c.startswith(("gen_", "est_"))]
    features = num_cols + cat_cols + bin_cols
    X = d[features].copy()
    y_reg = d["mean"].astype(float).copy()
    y_clf = d["exitoso"].astype(int).copy()
    meta = {
        "top_genres": top_genres,
        "top_studios": top_studios,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
        "bin_cols": bin_cols,
        "feature_count": len(features),
    }
    return d, X, y_reg, y_clf, meta


def preprocesador(meta: dict) -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="most_frequent")),
        ("oh", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, meta["num_cols"]),
        ("cat", cat_pipe, meta["cat_cols"]),
        ("bin", "passthrough", meta["bin_cols"]),
    ], remainder="drop")


def pretty_feature(name: str) -> str:
    name = name.replace("num__", "").replace("cat__", "").replace("bin__", "")
    replacements = {
        "log_usuarios": "Usuarios (log)", "tasa_puntuacion": "Tasa de puntuación",
        "log_episodios": "Episodios (log)", "duracion_min": "Duración (min)",
        "anio_c": "Año (centrado)", "n_generos": "N.º de géneros",
        "n_estudios": "N.º de estudios", "duracion_desconocida": "Duración desconocida",
        "episodios_cero": "Episodios = 0", "estudio_ausente": "Estudio ausente",
        "genero_ausente": "Género ausente", "tasa_ausente": "Tasa ausente",
        "formato_": "Formato: ", "clasificacion_": "Clasificación: ", "estado_": "Estado: ",
        "gen_": "Género: ", "est_": "Estudio: ",
    }
    for k, v in replacements.items():
        if name.startswith(k):
            name = name.replace(k, v, 1)
    return name.replace("_", " ").strip()


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
def metricas_regresion(y_true, y_pred, n_features: int) -> dict:
    n = len(y_true)
    r2 = r2_score(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    mae = mean_absolute_error(y_true, y_pred)
    adj = 1 - (1 - r2) * (n - 1) / (n - n_features - 1) if n > n_features + 1 else np.nan
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return {"R2": r2, "R2_ajustado": adj, "RMSE": rmse, "MAE": mae, "MAPE": mape, "n": n}


def metricas_clasificacion(y_true, y_pred, y_prob) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "exactitud": accuracy_score(y_true, y_pred),
        "precision": precision,
        "sensibilidad": recall,
        "especificidad": specificity,
        "f1": f1,
        "auc": roc_auc_score(y_true, y_prob),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n": int(len(y_true)),
    }


def evaluar_cv(model, X, y, tarea: str) -> dict:
    if tarea == "regresion":
        cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error"}
    else:
        cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scoring = {"auc": "roc_auc", "f1": "f1", "exactitud": "accuracy"}
    # n_jobs=1 evita el coste de arrancar procesos hijos en Windows; los
    # modelos de bosque ya paralelizan internamente sus árboles.
    res = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=1,
                         return_train_score=False, error_score="raise")
    out = {}
    for k in scoring:
        vals = res[f"test_{k}"]
        # sklearn devuelve el error como valor negativo (neg_root_mean_squared_error);
        # se invierte el signo para que la tabla muestre un RMSE positivo.
        if k.startswith("rmse"):
            vals = -vals
        out[f"cv_{k}_media"] = float(np.mean(vals))
        out[f"cv_{k}_sd"] = float(np.std(vals, ddof=1))
    return out


# ---------------------------------------------------------------------------
# Regresión
# ---------------------------------------------------------------------------
def regresion(X, y, meta, d):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    pre = preprocesador(meta)

    modelos = {
        "Referencia (media)": DummyRegressor(strategy="mean"),
        "Regresión lineal": LinearRegression(),
        "Ridge (validación interna)": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "Random Forest": RandomForestRegressor(
            n_estimators=120, min_samples_leaf=10, max_features=0.35,
            max_samples=0.8, n_jobs=-1, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=0.2, random_state=RANDOM_STATE),
    }

    rows, preds = [], {}
    best_name, best_r2 = None, -np.inf
    for name, model in modelos.items():
        pipe = Pipeline([("pre", clone(pre)), ("model", model)])
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        n_trans = pipe.named_steps["pre"].transform(X_tr.iloc[:1]).shape[1]
        m = metricas_regresion(y_te, pred, n_trans)
        cv = evaluar_cv(pipe, X_tr, y_tr, "regresion")
        rows.append({"modelo": name, **m, **cv})
        preds[name] = pred
        if m["R2"] > best_r2:
            best_r2, best_name = m["R2"], name
        print(f"    {name}: R²={m['R2']:.4f}, RMSE={m['RMSE']:.4f}", flush=True)

    tabla = pd.DataFrame(rows).sort_values("R2", ascending=False).round(5)
    best_pipe = Pipeline([("pre", clone(pre)), ("model", modelos[best_name])])
    best_pipe.fit(X_tr, y_tr)
    best_pred = preds[best_name]
    best_row = tabla[tabla["modelo"] == best_name].iloc[0].to_dict()

    # --- OLS para inferencia y supuestos ------------------------------
    pre_ols = clone(pre)
    Xtr_m = pd.DataFrame(pre_ols.fit_transform(X_tr), columns=pre_ols.get_feature_names_out())
    Xte_m = pd.DataFrame(pre_ols.transform(X_te), columns=pre_ols.get_feature_names_out())
    Xtr_sm = sm.add_constant(Xtr_m.astype(float), has_constant="add")
    Xte_sm = sm.add_constant(Xte_m.astype(float), has_constant="add")
    ols = sm.OLS(y_tr.values, Xtr_sm).fit()
    ols_pred = ols.predict(Xte_sm)
    ols_metrics = metricas_regresion(y_te, ols_pred, Xtr_m.shape[1])
    resid = ols.resid
    bp = sm.stats.diagnostic.het_breuschpagan(resid, Xtr_sm)
    dw = sm.stats.stattools.durbin_watson(resid)
    jb = sm.stats.stattools.jarque_bera(resid)
    shapiro = stats.shapiro(resid.sample(min(5000, len(resid)), random_state=RANDOM_STATE))
    cond = np.linalg.cond(Xtr_sm.values)

    coef = pd.DataFrame({
        "variable": [pretty_feature(c) for c in Xtr_sm.columns],
        "coeficiente": ols.params.values,
        "error_est": ols.bse.values,
        "t": ols.tvalues.values,
        "p": ols.pvalues.values,
        "ic95_inf": ols.conf_int()[0].values,
        "ic95_sup": ols.conf_int()[1].values,
    })
    coef = coef[coef["variable"] != "const"].copy()
    coef["abs_t"] = coef["t"].abs()
    coef = coef.sort_values("abs_t", ascending=False).drop(columns="abs_t").round(5)

    # VIF sobre predictores numéricos originales (sin dummies).
    X_vif = X_tr[meta["num_cols"]].copy()
    X_vif = X_vif.fillna(X_vif.median())
    vif = vif_table(X_vif).round(3)

    # Importancia por permutación del mejor modelo.
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_te), size=min(3000, len(X_te)), replace=False)
    X_imp = X_te.iloc[idx]
    y_imp = y_te.iloc[idx]
    pi = permutation_importance(best_pipe, X_imp, y_imp, scoring="r2",
                                n_repeats=5, random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({
        "variable": [pretty_feature(c) for c in X.columns],
        "importancia": pi.importances_mean,
        "sd": pi.importances_std,
    }).sort_values("importancia", ascending=False).head(18).round(5)

    payload = {
        "mejor_modelo": best_name,
        "mejor_R2": best_row["R2"], "mejor_RMSE": best_row["RMSE"],
        "mejor_MAE": best_row["MAE"], "mejor_R2_ajustado": best_row["R2_ajustado"],
        "mejor_cv_R2": best_row["cv_r2_media"], "mejor_cv_R2_sd": best_row["cv_r2_sd"],
        "mejor_cv_RMSE": best_row["cv_rmse_media"],
        "ols": {
            # Métricas fuera de muestra (test), coherentes con la tabla de modelos.
            "R2": ols_metrics["R2"], "R2_ajustado": ols_metrics["R2_ajustado"],
            "R2_train": ols.rsquared, "R2_ajustado_train": ols.rsquared_adj,
            "RMSE": ols_metrics["RMSE"], "MAE": ols_metrics["MAE"],
            "F": ols.fvalue, "F_p": ols.f_pvalue, "gl_modelo": int(ols.df_model),
            "gl_resid": int(ols.df_resid), "n": int(ols.nobs),
            "breusch_pagan_p": float(bp[1]), "durbin_watson": float(dw),
            "jarque_bera_p": float(jb[1]), "shapiro_p": float(shapiro.pvalue),
            "condicion": float(cond),
            "resid_std": float(np.std(resid, ddof=1)),
        },
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "n_features": meta["feature_count"],
        "top_genres": meta["top_genres"], "top_studios": meta["top_studios"],
        "vif_max": float(vif["VIF"].max()), "vif_min": float(vif["VIF"].min()),
        "importancia_top": imp.head(8).to_dict(orient="records"),
        "coef_top": coef.head(12).to_dict(orient="records"),
    }

    return (tabla, coef, vif, imp, best_pipe, X_tr, X_te, y_tr, y_te,
            best_pred, payload)


def figura_regresion(y_te, pred, payload, nombre_archivo="fig20_regresion_real_vs_predicho.png"):
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    hb = ax.hexbin(y_te, pred, gridsize=48, cmap="YlGnBu", mincnt=1, linewidths=0.2)
    lims = [min(y_te.min(), pred.min()) - 0.1, max(y_te.max(), pred.max()) + 0.1]
    ax.plot(lims, lims, color=PALETTE["coral"], lw=2, label="Predicción perfecta")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Puntuación real")
    ax.set_ylabel("Puntuación predicha")
    ax.set_title(f"Valor real vs. predicho · {payload['mejor_modelo']}")
    ax.text(0.03, 0.97,
            f"R² = {payload['mejor_R2']:.3f}\nRMSE = {payload['mejor_RMSE']:.3f}\n"
            f"MAE = {payload['mejor_MAE']:.3f}\nn = {len(y_te):,}".replace(",", "."),
            transform=ax.transAxes, va="top", fontsize=9.5, color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#DEE2E6"))
    cb = fig.colorbar(hb, ax=ax, shrink=0.8)
    cb.set_label("Número de títulos")
    ax.legend(loc="lower right")
    save_fig(fig, nombre_archivo)


def figura_residuos(y_te, pred, payload):
    resid = np.asarray(y_te) - np.asarray(pred)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5))
    ax = axes[0]
    ax.hexbin(pred, resid, gridsize=45, cmap="YlOrBr", mincnt=1)
    ax.axhline(0, color=PALETTE["coral"], lw=1.5)
    ax.set_xlabel("Valor predicho")
    ax.set_ylabel("Residuo (real − predicho)")
    ax.set_title("Homocedasticidad: residuos vs. predicción")
    ax = axes[1]
    stats.probplot(resid, dist="norm", plot=ax)
    ax.get_lines()[0].set_markerfacecolor(PALETTE["teal"])
    ax.get_lines()[0].set_markeredgecolor("none")
    ax.get_lines()[0].set_markersize(3)
    ax.get_lines()[1].set_color(PALETTE["coral"])
    ax.get_lines()[1].set_linewidth(2)
    ax.set_title("Normalidad: Q-Q de los residuos")
    ax.set_xlabel("Cuantiles teóricos")
    ax.set_ylabel("Cuantiles observados")
    fig.suptitle("Diagnóstico de los residuos del modelo de regresión",
                 fontsize=16, fontweight="bold", color=PALETTE["navy"], y=1.02)
    save_fig(fig, "fig21_residuos_regresion.png")


def figura_importancia_regresion(imp: pd.DataFrame):
    d = imp.sort_values("importancia")
    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    ax.barh(d["variable"], d["importancia"], xerr=d["sd"], color=PALETTE["teal"],
            height=0.66, error_kw=dict(ecolor=PALETTE["gray"], lw=0.8, capsize=2))
    ax.set_xlabel("Pérdida de R² al permutar la variable")
    ax.set_title("Variables más influyentes en la predicción de la puntuación")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig22_importancia_regresion.png")


# ---------------------------------------------------------------------------
# Clasificación
# ---------------------------------------------------------------------------
def clasificacion(X, y, meta):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    pre = preprocesador(meta)

    modelos = {
        "Regresión logística": LogisticRegression(max_iter=3000, class_weight="balanced",
                                                   random_state=RANDOM_STATE),
        "Naive Bayes": GaussianNB(),
        "Árbol de decisión": DecisionTreeClassifier(max_depth=6, min_samples_leaf=25,
                                                     class_weight="balanced",
                                                     random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=10,
                                                 max_features="sqrt", max_samples=0.8,
                                                 class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=RANDOM_STATE),
    }

    rows, probs, preds = [], {}, {}
    best_name, best_auc = None, -np.inf
    for name, model in modelos.items():
        pipe = Pipeline([("pre", clone(pre)), ("model", model)])
        pipe.fit(X_tr, y_tr)
        prob = pipe.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        m = metricas_clasificacion(y_te, pred, prob)
        cv = evaluar_cv(pipe, X_tr, y_tr, "clasificacion")
        rows.append({"modelo": name, **m, **cv})
        probs[name], preds[name] = prob, pred
        if m["auc"] > best_auc:
            best_auc, best_name = m["auc"], name
        print(f"    {name}: AUC={m['auc']:.4f}, F1={m['f1']:.4f}", flush=True)

    tabla = pd.DataFrame(rows).sort_values("auc", ascending=False).round(5)
    best_pipe = Pipeline([("pre", clone(pre)), ("model", modelos[best_name])])
    best_pipe.fit(X_tr, y_tr)
    best_prob = probs[best_name]
    best_pred = preds[best_name]
    best_metrics = metricas_clasificacion(y_te, best_pred, best_prob)

    # Importancia por permutación del mejor clasificador.
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(X_te), size=min(3000, len(X_te)), replace=False)
    pi = permutation_importance(best_pipe, X_te.iloc[idx], y_te.iloc[idx],
                                scoring="roc_auc", n_repeats=5,
                                random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.DataFrame({
        "variable": [pretty_feature(c) for c in X.columns],
        "importancia": pi.importances_mean,
        "sd": pi.importances_std,
    }).sort_values("importancia", ascending=False).head(18).round(5)

    # Curvas ROC y matriz de confusión.
    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    for name in modelos:
        fpr, tpr, _ = roc_curve(y_te, probs[name])
        auc_v = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_v:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", color=PALETTE["gray"], lw=1)
    ax.set_xlabel("Tasa de falsos positivos (1 − especificidad)")
    ax.set_ylabel("Tasa de verdaderos positivos (sensibilidad)")
    ax.set_title("Curvas ROC de los modelos de clasificación")
    ax.legend(loc="lower right", fontsize=8.2)
    save_fig(fig, "fig23_roc_clasificacion.png")

    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    cm = confusion_matrix(y_te, best_pred, labels=[0, 1])
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, square=True,
                xticklabels=["No exitoso", "Exitoso"],
                yticklabels=["No exitoso", "Exitoso"], ax=ax,
                annot_kws={"fontsize": 14, "fontweight": "bold"})
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Valor real")
    ax.set_title(f"Matriz de confusión · {best_name}")
    ax.text(0.5, -0.16,
            f"Exactitud {best_metrics['exactitud']*100:.1f}% · "
            f"Sensibilidad {best_metrics['sensibilidad']*100:.1f}% · "
            f"Especificidad {best_metrics['especificidad']*100:.1f}%",
            transform=ax.transAxes, ha="center", fontsize=8.8, color=PALETTE["navy"])
    save_fig(fig, "fig24_matriz_confusion.png")

    fig, ax = plt.subplots(figsize=(9.6, 6.4))
    d = imp.sort_values("importancia")
    ax.barh(d["variable"], d["importancia"], xerr=d["sd"], color=PALETTE["coral"],
            height=0.66, error_kw=dict(ecolor=PALETTE["gray"], lw=0.8, capsize=2))
    ax.set_xlabel("Pérdida de AUC al permutar la variable")
    ax.set_title("Variables más influyentes en la clasificación")
    ax.grid(axis="y", visible=False)
    save_fig(fig, "fig25_importancia_clasificacion.png")

    payload = {
        "mejor_modelo": best_name,
        "mejor_auc": best_metrics["auc"],
        "mejor_f1": best_metrics["f1"],
        "mejor_exactitud": best_metrics["exactitud"],
        "mejor_precision": best_metrics["precision"],
        "mejor_sensibilidad": best_metrics["sensibilidad"],
        "mejor_especificidad": best_metrics["especificidad"],
        "tn": best_metrics["tn"], "fp": best_metrics["fp"],
        "fn": best_metrics["fn"], "tp": best_metrics["tp"],
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "prevalencia_test": float(y_te.mean() * 100),
        "prevalencia_train": float(y_tr.mean() * 100),
        "importancia_top": imp.head(8).to_dict(orient="records"),
    }
    return tabla, imp, payload, best_pipe


# ---------------------------------------------------------------------------
# Agrupamiento
# ---------------------------------------------------------------------------
def clustering(d: pd.DataFrame, gen: pd.DataFrame):
    cols = ["mean", "log_usuarios", "log_episodios", "duracion_min", "anio"]
    X = d[cols].copy()
    X["duracion_min"] = X["duracion_min"].fillna(X["duracion_min"].median())
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    ks = list(range(2, 9))
    inertias, silhouettes = [], []
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(Xs), size=min(6000, len(Xs)), replace=False)
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = km.fit_predict(Xs)
        inertias.append(float(km.inertia_))
        silhouettes.append(float(silhouette_score(Xs[sample_idx], labels[sample_idx])))
        print(f"    k={k}: inercia={km.inertia_:.0f}, silueta={silhouettes[-1]:.4f}", flush=True)

    # k=4 ofrece cuatro perfiles estables e interpretables; se documenta la
    # comparación con el resto de soluciones.
    k_final = 4
    km = KMeans(n_clusters=k_final, n_init=20, random_state=RANDOM_STATE)
    labels = km.fit_predict(Xs)
    d = d.copy()
    d["cluster"] = labels

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    axes[0].plot(ks, inertias, marker="o", color=PALETTE["navy"], lw=2)
    axes[0].axvline(k_final, color=PALETTE["coral"], ls="--", lw=1.4)
    axes[0].set_xlabel("Número de clusters (k)")
    axes[0].set_ylabel("Inercia")
    axes[0].set_title("Método del codo")
    axes[1].plot(ks, silhouettes, marker="o", color=PALETTE["teal"], lw=2)
    axes[1].axvline(k_final, color=PALETTE["coral"], ls="--", lw=1.4)
    axes[1].set_xlabel("Número de clusters (k)")
    axes[1].set_ylabel("Coeficiente de silueta")
    axes[1].set_title("Evaluación de la silueta")
    fig.suptitle("Selección del número de clusters", fontsize=16,
                 fontweight="bold", color=PALETTE["navy"], y=1.02)
    save_fig(fig, "fig26_codo_silueta.png")

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Xp = pca.fit_transform(Xs)
    fig, ax = plt.subplots(figsize=(9.6, 6.8))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(Xp), size=min(7000, len(Xp)), replace=False)
    sc = ax.scatter(Xp[idx, 0], Xp[idx, 1], c=labels[idx], cmap="viridis",
                    s=13, alpha=0.45, linewidth=0)
    cent = pca.transform(km.cluster_centers_)
    ax.scatter(cent[:, 0], cent[:, 1], marker="X", s=240, c="white",
               edgecolor=PALETTE["navy"], linewidth=1.8, zorder=5)
    for i, (x, y) in enumerate(cent):
        ax.text(x, y, f"C{i + 1}", fontsize=10, fontweight="bold",
                color=PALETTE["navy"], ha="center", va="center")
    ax.set_xlabel(f"Componente 1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"Componente 2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("Agrupamiento K-means en el plano PCA")
    cb = fig.colorbar(sc, ax=ax, ticks=range(k_final))
    cb.set_label("Cluster")
    save_fig(fig, "fig27_clusters_pca.png")

    # Perfiles.
    prof = d.groupby("cluster").agg(
        n=("id", "size"),
        puntuacion=("mean", "mean"),
        mediana=("mean", "median"),
        usuarios=("num_list_users", "median"),
        episodios=("num_episodes", "median"),
        duracion=("duracion_min", "median"),
        anio=("anio", "median"),
        tasa_exito=("exitoso", "mean"),
        n_generos=("n_generos", "mean"),
    ).reset_index()
    prof["tasa_exito"] *= 100

    # Nombre interpretativo según el formato dominante y el nivel de puntuación.
    # Las reglas usan la mediana de cada perfil, no los centroides estandarizados,
    # para que el nombre sea legible.
    media_global = float(prof["puntuacion"].mean())
    names = []
    for _, row in prof.iterrows():
        if row["episodios"] >= 6:
            base = "Series"
        elif row["duracion"] >= 60:
            base = "Películas"
        elif row["duracion"] <= 10:
            base = "Cortos y música"
        else:
            base = "Catálogo clásico"
        if base in ("Series", "Películas"):
            base += " aclamadas" if row["puntuacion"] >= media_global else " de catálogo"
        names.append(base)
    # Desambiguar nombres repetidos conservando un identificador legible.
    final_names = []
    for i, nm in enumerate(names):
        if names.count(nm) > 1:
            nm = f"{nm} {names[:i + 1].count(nm)}"
        final_names.append(nm)
    prof["nombre"] = final_names
    # Ordenar por puntuación.
    prof = prof.sort_values("puntuacion", ascending=False).reset_index(drop=True)

    # Géneros distintivos por cluster (lift).
    g = gen.dropna(subset=["mean"]).merge(
        d[["id", "cluster"]], on="id", how="inner")
    overall = g["genero"].value_counts(normalize=True)
    rows = []
    for c in sorted(d["cluster"].unique()):
        sub = g[g["cluster"] == c]
        freq = sub["genero"].value_counts(normalize=True)
        lift = (freq / overall).dropna().sort_values(ascending=False)
        for genre, lf in lift.head(5).items():
            rows.append({"cluster": c, "genero": genre, "lift": lf,
                         "n_genero": int((sub["genero"] == genre).sum())})
    gcluster = pd.DataFrame(rows)

    # Mapa de calor de perfiles estandarizados.
    heat = prof.set_index("nombre")[["puntuacion", "usuarios", "episodios",
                                     "duracion", "anio", "n_generos"]]
    heat_z = (heat - heat.mean()) / heat.std(ddof=0)
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    sns.heatmap(heat_z, annot=heat.round(2), fmt=".1f", cmap="RdBu_r", center=0,
                linewidths=1, linecolor="white", cbar_kws={"shrink": 0.8},
                ax=ax, annot_kws={"fontsize": 8.0})
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Perfil de los clusters (color = z; texto = media original)")
    ax.tick_params(axis="x", rotation=25)
    save_fig(fig, "fig28_perfiles_clusters.png")

    payload = {
        "k_final": k_final,
        "silueta_k4": silhouettes[ks.index(k_final)],
        "silueta_max": max(silhouettes),
        "k_silueta_max": ks[int(np.argmax(silhouettes))],
        "inercia_k4": inertias[ks.index(k_final)],
        "var_pca": [float(v) for v in pca.explained_variance_ratio_],
        "perfiles": prof.round(3).to_dict(orient="records"),
        "generos_cluster": gcluster.round(4).to_dict(orient="records"),
        "tamanos": {int(k): int(v) for k, v in d["cluster"].value_counts().items()},
    }
    return prof, gcluster, d, payload


# ---------------------------------------------------------------------------
# Reglas de asociación
# ---------------------------------------------------------------------------
def reglas_asociacion(gen: pd.DataFrame):
    g = gen.dropna(subset=["mean"])
    onehot = pd.crosstab(g["id"], g["genero"]).gt(0)
    freq = apriori(onehot, min_support=0.01, use_colnames=True, max_len=2, verbose=0)
    rules = association_rules(freq, metric="lift", min_threshold=1.15)
    rules = rules[rules["confidence"] >= 0.30].copy()
    rules["antecedente"] = rules["antecedents"].apply(lambda x: ", ".join(sorted(x)))
    rules["consecuente"] = rules["consequents"].apply(lambda x: ", ".join(sorted(x)))
    rules = rules.sort_values(["lift", "confidence"], ascending=False).head(20)
    out = rules[["antecedente", "consecuente", "support", "confidence", "lift"]].round(4)
    return out


# ---------------------------------------------------------------------------
# Principal
# ---------------------------------------------------------------------------
def main() -> None:
    set_style()
    df = pd.read_csv(DATA_PROCESSED / "anime_clean.csv")
    gen = pd.read_csv(DATA_PROCESSED / "anime_generos.csv")
    est = pd.read_csv(DATA_PROCESSED / "anime_estudios.csv")

    d, X, y_reg, y_clf, meta = construir_features(df, gen, est)
    print(f"  Datos modelables: {len(d):,} títulos con puntuación")
    print(f"  Variables: {meta['feature_count']} "
          f"(numéricas={len(meta['num_cols'])}, categóricas={len(meta['cat_cols'])}, "
          f"binarias={len(meta['bin_cols'])})")

    print("\n  Regresión")
    (reg_tab, coef, vif, imp_reg, best_reg, X_tr, X_te, y_tr, y_te,
     best_pred, reg_payload) = regresion(X, y_reg, meta, d)

    print("\n  Clasificación")
    clf_tab, imp_clf, clf_payload, best_clf = clasificacion(X, y_clf, meta)

    print("\n  Agrupamiento")
    prof, gcluster, d_cluster, clus_payload = clustering(d, gen)

    print("\n  Reglas de asociación")
    reglas = reglas_asociacion(gen)
    print(f"    {len(reglas)} reglas retenidas")

    # Guardado de tablas.
    save_table(reg_tab, "tab14_modelos_regresion.csv")
    save_table(coef, "tab15_coeficientes_ols.csv")
    save_table(vif, "tab16_vif.csv")
    save_table(imp_reg, "tab17_importancia_regresion.csv")
    save_table(clf_tab, "tab18_modelos_clasificacion.csv")
    save_table(imp_clf, "tab19_importancia_clasificacion.csv")
    save_table(prof, "tab20_perfiles_clusters.csv")
    save_table(gcluster, "tab21_generos_clusters.csv")
    save_table(reglas, "tab22_reglas_asociacion.csv")

    # Guardado de predicciones para trazabilidad.
    pd.DataFrame({"real": y_te.values, "predicho": best_pred,
                  "residuo": y_te.values - best_pred}).to_csv(
        DATA_PROCESSED / "predicciones_regresion.csv", index=False, encoding="utf-8-sig")
    d_cluster[["id", "title", "mean", "cluster", "formato", "anio"]].to_csv(
        DATA_PROCESSED / "anime_clusters.csv", index=False, encoding="utf-8-sig")

    figura_regresion(y_te, best_pred, reg_payload)
    figura_residuos(y_te, best_pred, reg_payload)
    figura_importancia_regresion(imp_reg)

    payload = {
        "regresion": reg_payload,
        "clasificacion": clf_payload,
        "clustering": clus_payload,
        "reglas_top": reglas.head(8).to_dict(orient="records"),
        "n_modelables": int(len(d)),
        "umbral_exito": float(SCORE_THRESHOLD),
        "prevalencia_global": float(y_clf.mean() * 100),
        "features": meta,
    }
    save_json(payload, "predictivo.json")

    print("\nResumen predictivo")
    print(f"  Mejor regresión: {reg_payload['mejor_modelo']} "
          f"R²={reg_payload['mejor_R2']:.4f}, RMSE={reg_payload['mejor_RMSE']:.3f}")
    print(f"  OLS: R²={reg_payload['ols']['R2']:.4f}, "
          f"F={reg_payload['ols']['F']:.1f}, p={reg_payload['ols']['F_p']:.2e}")
    print(f"  Mejor clasificación: {clf_payload['mejor_modelo']} "
          f"AUC={clf_payload['mejor_auc']:.4f}, F1={clf_payload['mejor_f1']:.4f}, "
          f"Exactitud={clf_payload['mejor_exactitud']:.4f}")
    print(f"  Clustering: k={clus_payload['k_final']}, "
          f"silueta={clus_payload['silueta_k4']:.4f}")


if __name__ == "__main__":
    main()
