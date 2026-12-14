# Architecture and defense guide

Complements the technical report (`PyBI_Studio_Report.docx`) with more detail for the oral defense.

## Modules

Arrows mean "uses". The calculation code never uses the interface.

```mermaid
flowchart TD
    APP[app.py: menu] --> PAGES[ui/pages: one file per page]
    PAGES --> STATE[ui/state.py: what the app remembers]
    PAGES --> EDIT[ui/components.py, ui/chart_editor.py]
    subgraph CORE[core: no Streamlit]
        LOADER[loader.py] --> PARSING[parsing.py]
        CLEANING[cleaning.py] --> PROFILING[profiling.py]
        CHARTS[charts.py] --> METRICS[metrics.py]
        REPORT[report.py] --> CHARTS
        REPORT --> FILTERS[filters.py]
        ASSISTANT[assistant.py] --> METRICS
    end
    subgraph ML[ml: no Streamlit]
        TRAINING[training.py] --> MODELS[models.py]
        TRAINING --> EVALUATION[evaluation.py]
        PLOTS[plots.py] --> TRAINING
    end
    STATE --> CORE
    PAGES --> CORE
    PAGES --> ML
```

**Why separate them?** The same function feeds a KPI, a chart and an export, so they cannot disagree. The calculations are tested without a browser. The interface could be replaced without touching them.

## Data flow

```mermaid
flowchart LR
    FILE[File] -->|loader| ORIGINAL[Original data, never modified]
    ORIGINAL -->|replay recipe| CLEANED[Cleaned data]
    CLEANED -->|filters| FILTERED[Filtered data]
    FILTERED --> KPI[KPIs, charts, chat, CSV, HTML]
    ORIGINAL -->|recipe without leaking steps| MLDATA[Training data]
    MLDATA -->|split| TRAIN[Training rows]
    MLDATA -->|split| TEST[Test rows]
    TRAIN -->|fit| PIPE[Pipeline]
    PIPE --> PRED[Predictions and metrics]
    TEST --> PRED
```

## The six separate objects (section 5.2 of the assignment)

| Object | Where | Saved in |
|---|---|---|
| Imported dataset | `loader.Dataset` | not saved |
| Cleaned dataset | calculated from the recipe, a list of `cleaning.Step` | recipe JSON |
| Filters | `filters.Filter` | report JSON |
| KPI definitions | `metrics.KPI` | report JSON |
| Chart specifications | `charts.ChartSpec` | report JSON |
| Model configuration | `training.TrainingConfig` | not saved |

**Dataset identity.** A dataset is identified by a hash of its bytes and reading options, not by its file name. The cleaned data has a *version*: the hash of that identity plus the recipe. When the version changes, cached results are recalculated and old models are marked as outdated.

**Changing dataset.** `report.keep_compatible()` keeps what still fits and lists what was removed and why.

## Requirements and evidence

| Requirement | Code | Test |
|---|---|---|
| UC-01 import and profile | `loader.py`, `profiling.py` | `test_loader.py` |
| UC-02 clean, compare before and after | `cleaning.py` | `test_cleaning.py` |
| UC-03 chart and filters | `charts.py`, `filters.py` | `test_bi.py` |
| UC-04 save and reload a report | `report.py` | `test_report_round_trip` |
| UC-05 train and interpret | `training.py`, `evaluation.py` | `test_ml.py` |
| UC-06 replace the dataset | `state.replace_dataset` | `test_switching_dataset_reports_what_was_removed` |
| No leakage | `build_pipeline` | `test_preprocessing_learns_nothing_from_the_test_set` |
| Three unrelated domains | `sample_data/` | fixture `any_sample` |
| Errors explained, no crash | `PyBIError`, `components.guard` | every `*refused*` and `*broken*` test |

## Choices you should be able to defend

**How is a column type detected?** Text files are read entirely as text. A column is converted only if *every* value qualifies. One bad value keeps the column as text, and the cleaning page lists the bad values.

**Why a pipeline?** `Pipeline.fit` receives only training rows. The median used to fill gaps, the categories to encode and the mean and deviation used for scaling are therefore learned from training rows. The test rows are only transformed.

**Why scale for SVC and not for trees?** SVC, k-nearest neighbours, logistic and ridge regression depend on distances or penalties, so a column in thousands would dominate one in units. Trees only compare one column to a threshold.

**Standard deviation with n-1 or n?** n-1, the sample version, because data is usually a sample.

**What is missing when a sum is empty?** The sum of only missing values is shown as `n/a`, not 0.

**What is "stratified"?** The random split keeps the same class proportions in training and test.

**When is a random split wrong?** When rows follow time. Training on Thursday to predict Wednesday is not a real situation. The chronological split keeps equal timestamps on the same side.

**What do C and gamma do?** C sets how strictly the model follows training points. Gamma sets how far the influence of each point reaches. Both high: memorisation.

**Why compare with a naive rule?** If 93% of orders are not returned, always answering "not returned" gives 93% accuracy.

**Why can't a pie chart show averages?** Averages do not add up to a meaningful whole.

## Small modifications a jury could ask for

| Request | Where |
|---|---|
| Add an aggregation such as the range (max - min) | `AGGREGATIONS` and `_reduce` in `metrics.py` |
| Add an algorithm | one `ModelInfo` in `models.py`; its settings appear in the interface by themselves |
| Add a cleaning operation | one function, plus its name in `OPERATIONS` in `cleaning.py`, plus a form in `pages/cleaning.py` |
| Change the outlier rule | `outlier_limits` in `profiling.py` |
| Change the maximum number of pie slices | `MAX_SLICES` in `charts.py` |
| Change colours | `PALETTE` in `charts.py`, `.streamlit/config.toml` for the interface |

## Libraries beyond the recommended list

Only **pyarrow**, to read Parquet. Streamlit already depends on it.

## Known limitations

- One table at a time; no joins and no connection to a database server.
- Everything is in memory.
- Times with a zone are converted to UTC, and the original zone is not kept.
- Excel files: the displayed format (such as leading zeros shown on a number) is not visible to the app, only the stored value.
- Permutation importance is measured on at most 500 test rows.
- The assistant understands a fixed vocabulary in English and a little French.
- The web page export is HTML. Use the browser's Print command for a PDF.
