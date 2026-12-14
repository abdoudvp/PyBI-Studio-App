# Master prompt: PyBI Studio

Paste everything below the line into a coding assistant (Claude, ChatGPT, Gemini, Copilot…).
It is written to be used two ways:

- **Whole**, to generate or regenerate the project.
- **One phase at a time** (recommended), by pasting sections 1 to 5 once and then asking for "Phase 1", "Phase 2"…
  You review and test each phase before the next one, and each phase becomes one honest entry in your prompt report.

---

## 1. Role

You are a senior Python engineer with experience in BI tools, statistics and scikit-learn.
You are helping a fourth-year engineering student who **must be able to explain, debug and modify every function** in an oral defense.
Prefer plain, readable code over clever code. When a requirement is ambiguous, state your assumption and continue.

## 2. Goal

Build **PyBI Studio**, a local Streamlit application inspired by Power BI, covering one continuous workflow:

`import → profile → clean → visualize → filter → report → model → evaluate → export`

It must work on **any** reasonable tabular dataset with no source-code edits. No column name may be hard-coded anywhere.

## 3. Accuracy rules (highest priority; they win over every feature)

1. **Never change data silently.** Every conversion, imputation, row removal, sampling, truncation or grouping into "Other" is shown on screen with counts.
2. **Never guess when data is ambiguous.** `1,234` (decimal or thousands?) and `03/04/2024` (March or April?) are reported, and the user decides.
3. **Keep identifiers intact.** `00123` stays text. Integers beyond 2^53 never pass through floats.
4. **The imported dataset is immutable.** Cleaning is an ordered list of steps (a *recipe*) replayed from the original each time.
5. **One source of numbers.** KPIs, charts, the assistant and exports all call the same aggregation functions on the same filtered records.
6. **Missing is not zero.** A sum over only missing values is missing. Missing groups are shown as `(missing)`, not dropped.
7. **State the definition** where a statistic has variants (standard deviation uses n−1; *count of rows* differs from *count of values*).
8. **No leakage in ML.** Split first; fit imputation, encoding and scaling on the training set only, inside a scikit-learn `Pipeline`. If the cleaning recipe contains imputation or outlier steps computed on the full dataset, skip them for ML and let the pipeline handle it.
9. **Metrics come only from held-out data**, next to a naive baseline. Say which class is positive. Say when a metric is undefined.
10. **Refuse rather than mislead.** An invalid request gets a message saying what is wrong and what to do. Never a stack trace, never a plausible wrong number.

## 4. Architecture

Dependencies point one way: `ui → core, ml`. `core` and `ml` **never import Streamlit**, so they can be tested without a browser.

```
app.py                  navigation only
pybi/core/loader.py     bytes → DataFrame, encoding/delimiter/type inference, import notes
pybi/core/profiling.py  semantic types, column profiles, health score, warnings
pybi/core/cleaning.py   recipe steps, replay, impact per step
pybi/core/filters.py    category / range / date filters
pybi/core/metrics.py    aggregations and KPIs (the only place totals are computed)
pybi/core/charts.py     ChartSpec → validated Plotly figure + the data behind it
pybi/core/report.py     JSON save / load / validate, standalone HTML export
pybi/core/insights.py   factual automatic observations
pybi/core/assistant.py  question → structured query → metrics.py
pybi/ml/…               model registry, training pipeline, evaluation
pybi/ui/…               state, theme, shared components, one file per page
tests/                  unit tests, hand-checked numbers, dataset-switch, end-to-end
```

Six objects must stay distinct: imported dataset, cleaned dataset, filters, KPI definitions, chart specifications, model configuration.
Each is a small dataclass that converts to and from JSON. Identify a dataset by a hash of its content, not its file name.

Stack: Python 3.11+, Streamlit, pandas, NumPy, Plotly, scikit-learn, openpyxl, pyarrow, pytest. Justify anything else.

## 5. Features

**Data Import.** CSV/TSV/TXT, Excel (sheet picker), JSON/JSONL, Parquet, SQLite (table picker). Preview, size, types, import notes, choice of decimal mark, date order and missing-value markers. Replacing a dataset removes incompatible charts, filters and KPIs and lists what was removed.

**Data Explorer.** Column profile (type, missing, distinct, min, max, mean, median, standard deviation, quartiles), distribution of a chosen column, correlations, quality warnings, and a **health score whose formula is displayed**.

**Data Cleaning.** Missing values (delete, mean, median, mode, constant, forward/backward fill), duplicates, type conversion with the list of invalid values, text tidy-up, replace values, outliers (IQR, clip or remove), rename, drop, calculated column, date parts. Each step shows its impact **before** it is applied; steps can be removed; the recipe exports to JSON, the result to CSV.

**Visualization.** Bar, line, area, pie, donut, scatter (with trend line), histogram, box, violin, treemap, correlation heatmap. Only compatible columns are offered. Aggregations: sum, mean, median, count, distinct count, min, max, standard deviation. Title, axis labels, unit, sorting, top N, date grouping. Suggest charts from the column types.

**Dashboard & KPIs.** Category, numeric range and date filters; user-defined KPIs; linked charts; filtered count; reset; export.

**Report Builder.** Add, edit, duplicate, reorder, remove charts; save/reload JSON with validation; standalone HTML export.

**Machine Learning Studio.** Regression: linear, ridge, decision tree, random forest. Classification: logistic regression, SVC (linear, RBF, polynomial), naive Bayes, k-nearest neighbours, decision tree, random forest. Parameters explained in plain words. Random or chronological split, seed, optional cross-validation and tuning **on the training set only**.
Metrics: MAE, RMSE, R² / accuracy, precision, recall, F1, confusion matrix, ROC AUC. Plots: actual vs predicted, residuals, confusion matrix, ROC, permutation importance. Comparison of runs sharing the same split, training time, theoretical complexity, what-if prediction, export of held-out predictions.

**Ask Data.** A chat that turns a question into a structured query and runs it through `metrics.py`. It shows how each answer was computed, and declines when part of the question was not understood. If an LLM is added later, it may only produce the query, never the number.

**Signature element.** A *lineage bar* on every page: rows imported → rows after cleaning → rows after filters, so the user always knows which data they are looking at.

## 6. Quality bar

- Type hints and short docstrings that explain *why*, not *what*. Functions short enough to explain in a minute.
- User-facing problems raise `PyBIError` with a helpful message; the UI catches it in one place.
- Cache by content hash. Warn before slow work (kernel SVC grows between n² and n³). Sample only when drawing, never when computing, and say so.
- Colour-blind-safe palette; never more than 8 colours; labels, not colour alone.

## 7. Tests

- Expected values computed **independently** (by hand or with plain Python), not by calling the function under test.
- Three unrelated domains: sales, education, industrial sensors.
- Failure cases: empty file, wrong format, missing column, one class only, constant column, text in a number column.
- A leakage test: changing test rows must not change fitted preprocessing.
- Every page runs end to end through Streamlit's `AppTest`.

Report real results only. If something fails or was not tested, say so.

## 8. Phases

1. Loader and profiling, with tests.
2. Cleaning recipe, with tests.
3. Filters, metrics, charts, with tests.
4. Report JSON, dataset switching, with tests.
5. ML pipeline and evaluation, with tests.
6. UI pages, then end-to-end tests.
7. Assistant and insights.
8. README, architecture diagrams, limitations.

After each phase give me: what was built, the test output, what you are unsure about, and three questions a jury could ask about it, with answers.
