# Data Mining — What Makes an Anime Successful?

Final project for the **Data Mining** course at Universidad Rafael Urdaneta.
It analyzes 25,792 titles from MyAnimeList to answer a simple but demanding
question: **which characteristics are associated with an anime's rating, and to
what extent can that rating be predicted?**

The work walks through the three classic stages of data analysis —descriptive,
diagnostic and predictive— and delivers all intermediate results in a
reproducible way.

---

## 1. Research question

- Is an anime's average score associated with its **genre** and its **studio**?
- Which other variables —format, rating, popularity, duration, era— best explain
  that score?
- Is it possible to anticipate a title's score or probability of success from its
  observable characteristics?

**Working hypothesis:** genre and studio influence the rating, but their effect is
smaller than that of format, rating classification and popularity.

---

## 2. Data

| Item | Detail |
|---|---|
| Source | [Anime Dataset](https://github.com/meesvandongen/anime-dataset) (GitHub) |
| File | `anime-standalone.csv` |
| Records | 25,792 titles |
| Original variables | 18 |
| Titles with a valid score | 19,592 (76.0%) |
| Time coverage | 1917–2027 |
| Use | Read-only; the original file **is not modified** |

The file is downloaded to `data/raw/anime-standalone.csv` and verified with SHA-256.
The fingerprint, download date and quality dictionary are recorded in
`outputs/results/calidad.json`.

> **Note:** the source repository is not modified, and no push, issues or pull
> requests are made against it. The project only consumes a local copy of the CSV.

---

## 3. Project structure

```text
.
├── data/
│   ├── raw/                    # original CSV (untouched)
│   └── processed/              # cleaned data, predictions and clusters
├── src/
│   ├── config.py               # paths, palette and parameters
│   ├── utils.py                # figure styling, formatting and utilities
│   ├── 01_preprocess.py        # download, audit and cleaning
│   ├── 02_descriptive.py       # descriptive analysis
│   ├── 03_diagnostic.py        # tests and associations
│   ├── 04_predictive.py        # models, clustering and rules
│   └── run_all.py              # full pipeline execution
├── outputs/
│   ├── figures/                # 29 high-resolution PNG figures
│   ├── tables/                 # 27 CSV tables (23 results + 4 appendices)
│   └── results/                # metrics in JSON
├── requirements.txt
└── README.md
```

---

## 4. Requirements and installation

Tested with **Python 3.12** on Windows. From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Main dependencies: `pandas`, `numpy`, `scipy`, `statsmodels`, `scikit-learn`,
`matplotlib`, `seaborn`, `mlxtend`, `wordcloud` and `pillow`.

---

## 5. Running the pipeline

### Full pipeline

```powershell
$env:PYTHONIOENCODING = "utf-8"
python -m src.run_all
```

### Stage by stage

```powershell
python -m src.01_preprocess
python -m src.02_descriptive
python -m src.03_diagnostic
python -m src.04_predictive
```

Each script reads the outputs of the previous stage and writes its results to
`outputs/`. The global seed is **42**, so splits, models and figures are
reproducible.

---

## 6. Methodology

### 6.1. Preprocessing

- Download and SHA-256 verification of the original CSV.
- Cleaning of dates, durations, episodes and categories.
- Derived variables: `log_usuarios`, `log_puntuantes`, `log_episodios`,
  `tasa_puntuacion`, `exitoso` (score ≥ 7.0).
- Expanded genre and studio tables (long format).
- **Missing scores are not imputed**: score analyses use 19,592 cases.
- **`rank` is excluded** from the models because it is perfectly determined by
  the score (Spearman = −1) and would cause information leakage.

### 6.2. Descriptive analysis

Measures of central tendency, dispersion, position and shape; frequencies by
format, status and rating; means by genre, studio, year and decade; word cloud,
box plots, scatter plots and heatmaps.

### 6.3. Diagnostic analysis

- Normality: D'Agostino and Shapiro-Wilk.
- Homoscedasticity: Levene.
- Non-parametric tests: Mann-Whitney and Kruskal-Wallis, with effect sizes
  (rank r, ε²).
- Association between categorical variables: chi-square and Cramér's V.
- Pearson and Spearman correlations.
- Profile of successful titles with Cohen's d.
- Multiple-comparison correction by FDR (Benjamini-Hochberg).

### 6.4. Predictive analysis

- **Regression:** linear regression, Ridge, Random Forest and HistGradientBoosting.
- **Classification:** logistic regression, decision tree, Random Forest and Naive Bayes.
- **Clustering:** K-means with *k* selection by elbow and silhouette; PCA projection.
- **Association rules:** Apriori on the binary title × genre matrix.
- Evaluation with RMSE, MAE, R², AUC, F1, sensitivity, specificity and 5-fold
  cross-validation.

---

## 7. Main findings

| Finding | Evidence |
|---|---|
| The average score is 6.469 (SD = 0.857) and almost symmetric | 19,592 titles; CV = 13.25% |
| Format is the categorical factor with the largest effect | Kruskal-Wallis H = 3,004.88; ε² = 0.153 |
| Popularity is the variable most associated with score | Spearman's ρ = 0.670 |
| The successful title is popular, multi-genre, long and recent | Cohen's d: users 1.61; genres 0.88 |
| Non-linear regression predicts the score well | HistGradientBoosting: R² = 0.713; RMSE = 0.459 |
| Success classification reaches a high AUC | Random Forest: AUC = 0.922; F1 = 0.733 |
| The catalog organizes into four profiles | Acclaimed films and series, shorts and music, classic catalog |
| Genres appear in cohesive bundles | Team Sports → Sports: lift = 29.28 |

**Central conclusion:** anime ratings are multi-causal and partially predictable.
Genre and studio contribute information, but the main weight falls on format,
rating classification and popularity. The models help rank and prioritize; they
do not replace human judgment.

---

## 8. Generated outputs

- `outputs/figures/` — 29 PNG figures at 220 dpi.
- `outputs/tables/` — 27 CSV tables (23 results and 4 appendices).
- `outputs/results/` — metrics and metadata in JSON.

---

## 9. Reproducibility and good practices

- Paths relative to the project root (`data/`, `src/`, `outputs/`).
- Seed 42 in all splits and models.
- The original CSV is kept intact and verified with SHA-256.
- Figures and tables are generated from the JSON files and data, not from
  hand-written values, to avoid inconsistencies.
- Tables are saved in UTF-8 with BOM so they open directly in Excel.
- Figures are saved as high-resolution PNGs for printing and high-quality viewing.

---

## 10. Limitations

- Observational and cross-sectional study: associations do not imply causality.
- Selection bias: 24% of titles have no score.
- Omitted variables: budget, creative team, marketing, critical reception,
  streaming availability, text and image.
- A single source (MyAnimeList), with a specific community.
- Incomplete data and future dates in a minority of records.
- Limited hyperparameter search; nested validation was not used.

Future work can incorporate textual and production data, build a temporal panel
and apply quasi-experimental designs to move closer to causality.

---

## 11. Authorship

**Rebecca Saras** — ID 32.039.073
Data Mining · Universidad Rafael Urdaneta · December 2026
