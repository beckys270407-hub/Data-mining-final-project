"""Utilidades compartidas: estilo de figuras, guardado y formato."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import CATEGORICAL, FIGURES, PALETTE, RESULTS, TABLES


# ---------------------------------------------------------------------------
# Estilo global
# ---------------------------------------------------------------------------
def set_style() -> None:
    mpl.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 220,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "font.family": "Segoe UI",
        "font.size": 10.5,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["navy"],
        "axes.labelsize": 11,
        "axes.labelcolor": PALETTE["navy"],
        "axes.edgecolor": "#D9D9D9",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E8E8E8",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.8,
        "axes.axisbelow": True,
        "xtick.color": "#495057",
        "ytick.color": "#495057",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.autolayout": False,
    })


def save_fig(fig: plt.Figure, name: str, tight: bool = True) -> Path:
    path = FIGURES / name
    if tight:
        fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    else:
        fig.savefig(path, dpi=220, facecolor="white")
    plt.close(fig)
    print(f"  [figura] {path.name}")
    return path


# ---------------------------------------------------------------------------
# Persistencia
# ---------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    path = TABLES / name
    df.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"  [tabla ] {path.name}")
    return path


def save_json(obj: Any, name: str) -> Path:
    path = RESULTS / name

    def _clean(x):
        if isinstance(x, dict):
            return {str(k): _clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_clean(v) for v in x]
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.bool_,)):
            return bool(x)
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
        return x

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_clean(obj), fh, ensure_ascii=False, indent=2)
    print(f"  [json  ] {path.name}")
    return path


def load_json(name: str) -> dict:
    with open(RESULTS / name, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# Formato
# ---------------------------------------------------------------------------
def pval(p: float, decimals: int = 3) -> str:
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "—"
    if p < 0.001:
        return "< .001"
    return f"{p:.{decimals}f}".replace("0.", ".")


def num(x: float, decimals: int = 2, comma: bool = False) -> str:
    """Formatea con separador de miles y coma decimal opcional (estilo ES)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "—"
    if comma:
        s = f"{x:,.{decimals}f}"
        return s.replace(",", "X").replace(".", ",").replace("X", ".")
    return f"{x:,.{decimals}f}"


def pct(x: float, decimals: int = 1) -> str:
    return f"{x:.{decimals}f}%".replace(".", ",")


def stars(p: float) -> str:
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Estadística auxiliar
# ---------------------------------------------------------------------------
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, size=len(values), replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def cronbach_alpha(df: pd.DataFrame) -> float:
    """Alfa de Cronbach (útil como referencia de consistencia; no esencial)."""
    df = df.dropna()
    k = df.shape[1]
    if k < 2:
        return np.nan
    item_vars = df.var(axis=0, ddof=1).sum()
    total_var = df.sum(axis=1).var(ddof=1)
    return float((k / (k - 1)) * (1 - item_vars / total_var))


def cramers_v(chi2: float, n: int, r: int, k: int) -> float:
    """V de Cramér con corrección para tablas 2x2."""
    if n == 0:
        return np.nan
    return float(math.sqrt(chi2 / (n * (min(r, k) - 1))))


def rank_biserial(u: float, n1: int, n2: int) -> float:
    """Tamaño de efecto r para Mann-Whitney (positivo si el primer grupo es mayor)."""
    return float((2 * u) / (n1 * n2) - 1) if n1 and n2 else np.nan


def eta2_kruskal(h: float, n: int, k: int) -> float:
    """Eta cuadrado (epsilon cuadrado) para Kruskal-Wallis."""
    return float((h - k + 1) / (n - k)) if n > k else np.nan


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Factor de inflación de varianza calculado por regresiones auxiliares."""
    from sklearn.linear_model import LinearRegression
    rows = []
    X = X.select_dtypes(include=[np.number]).dropna(axis=1, how="all")
    for col in X.columns:
        y = X[col].values
        # Una columna constante no aporta información y haría indefinido el
        # VIF (1 / (1 - R²) con R² = 0 y varianza nula). Se marca como 1.
        if np.nanstd(y) == 0:
            rows.append((col, 1.0))
            continue
        others = X.drop(columns=[col])
        if others.shape[1] == 0:
            rows.append((col, 1.0))
            continue
        mask = ~np.isnan(y)
        model = LinearRegression().fit(others.loc[mask].values, y[mask])
        r2 = model.score(others.loc[mask].values, y[mask])
        rows.append((col, float(1 / (1 - r2)) if r2 < 1 else np.inf))
    return pd.DataFrame(rows, columns=["variable", "VIF"]).sort_values("VIF", ascending=False)


def ensure_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df


def short_label(text: str, max_len: int = 28) -> str:
    return text if len(text) <= max_len else text[: max_len - 1] + "…"
