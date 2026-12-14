# PyBI Studio

**Authors:** Bellil Mohamed Eldjaoued and Hennous Abderrahmene (ING4)

A local, no-code tool to import, clean, explore, visualize and model any table. Built with Python and Streamlit.

`import → profile → clean → visualize → filter → report → model → evaluate → export`

## Start

**Windows with Anaconda:** double-click `run.bat`. The app opens at http://localhost:8501.

**Any system**, with Python 3.11 or newer (tested with 3.14):

```
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Stop it with Ctrl+C in the terminal.

> If Windows reports that an *Application Control policy has blocked this file*, use the Anaconda Python. This happened with scikit-learn in a separately installed Python on the development computer.

## Five-minute demonstration

1. **Data Import:** choose *Sales*. Show the detected types.
2. **Data Explorer:** 12 duplicates and untidy region names are reported.
3. **Data Cleaning:** remove the duplicates, then *Text and values* → tidy `region` with *title*. Compare before and after.
4. **Visualization:** build a bar chart of revenue by region and add it to the report.
5. **Dashboard & KPIs:** create starter KPIs, filter on a product. The KPIs, charts and row counter change together.
6. **Report Builder:** save the JSON, remove a chart, load the file again.
7. **Machine Learning Studio:** predict `returned` with logistic regression. Accuracy is high, yet the app says the model is not useful. Explain why.
8. **Data Import:** choose *Industrial sensors*. The app lists what no longer fits. Then predict `state` with SVC.

## Tests

```
python -m pytest
```

Expected totals are calculated separately with the `csv`, `math` and `statistics` modules, and ML metrics are checked by hand.

## Folders

| Folder | Content |
|---|---|
| `pybi/core` | loading, profiling, cleaning, filters, metrics, charts, reports, assistant |
| `pybi/ml` | algorithms, training, evaluation, plots |
| `pybi/ui` | pages, state and shared components |
| `tests` | unit and end-to-end tests |
| `sample_data` | three synthetic datasets and the script that creates them |
| `docs` | **technical report** (`PyBI_Studio_Report.docx` and `.pdf`), feasibility report, master prompt, architecture and defense guide, prompt history |

Your data stays on your computer. The app makes no request to an outside service.
