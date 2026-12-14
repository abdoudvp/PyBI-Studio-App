# Feasibility report: PyBI Studio

## Verdict

The project is feasible for one student, and the first version is working. Your ideas match the assignment closely: everything you listed is either required by the PDF or a sensible extension of it.

Three things could cost you marks. None of them is a missing feature:

1. **Wrong numbers that look right.** This is the main technical risk, and the reason for most design choices below.
2. **Not being able to explain the code.** Oral defense is 15% of the grade, and the jury may ask for a live modification.
3. **The prompt report.** It is 10% of the grade and must contain your real prompts and your own changes. See `prompt_history.md`.

## Your ideas, one by one

| Your idea | Feasible? | My opinion | What was built |
|---|---|---|---|
| Business analysis tool like Power BI | Yes, at a smaller scale | Do not compete on quantity of features. Power BI's data model, DAX language and sharing service took years. Compete on **transparency**: every number can be explained. | A *lineage bar* on each page shows rows imported, cleaned and filtered |
| Import all dataset formats | Partly | "All formats" has no end. Cover the ones people really have. Leave out pickle: opening one can run hidden code. | CSV, TSV, TXT, XLSX, XLSM, JSON, JSONL, Parquet, SQLite |
| Show statistics, types, missing values | Yes | Easy to do, and easy to do wrong. Type detection is where most tools damage data silently. | Profile, warnings, and a health score whose formula is shown |
| Converter, imputer, deleter, cleaning | Yes | The best design decision in the project: store cleaning as a **recipe** and never edit the original. | 12 operations, each with a preview; steps can be removed; recipe saved as JSON |
| Data explorer | Yes | Required by the PDF | Columns, distributions, correlations, observations |
| Many interactive charts | Yes | Plotly gives zoom, hover and export for free. The real work is **refusing misleading charts**, such as a pie of averages. | 11 chart types, suggestions based on column types |
| Dashboard with KPIs and calculations | Yes | All numbers must come from one function, or a KPI and a chart will disagree one day. | KPIs, 3 filter types, linked charts, 9 calculations |
| Machine learning with parameters and metrics | Yes | scikit-learn makes training easy. Honest evaluation is the hard part. | 10 algorithms, comparison, search, cross-validation, what-if |
| SVM with RBF kernel | Yes | Works well up to about 10,000 rows, then slows down | Kernel, C, gamma, degree; a warning on large data |
| AI chatbox (optional) | Yes, with a limit | A language model must **never calculate**. It can invent a believable number. | An offline assistant that translates questions into queries. It is rule-based, not a language model |
| Time complexity and response time | Yes | Show both theory and measurement | Cost formula per algorithm, measured training time per run |
| Clean architecture | Yes | Worth 15%, and it makes the defense easier | The calculation code never imports Streamlit, so it is tested without a browser |

## Problems in the ideas, and the solutions chosen

**"Complete accuracy" needs a definition.** No tool can guarantee that data is true. What a tool can guarantee is that it does not change or misreport it. So the rule became: *never change silently, never guess, and refuse rather than mislead.* Examples from the app:

- `1,234` could be 1.234 or 1234. The app reports the ambiguity and you choose.
- `03/04/2024` could be March or April. Same treatment.
- `00123` stays text, because converting it to 123 destroys a student code.

**Cleaning and machine learning conflict.** Filling gaps with the column mean *before* splitting leaks information from the test set into training, so the score looks better than it is. Many student projects have this error. Here the ML page skips such steps and fills gaps using training rows only.

**Accuracy is a trap on unbalanced classes.** On the sales sample, a model that predicts `returned` reaches 92.9% accuracy and never finds a single return. The app compares every model to a naive rule and says when it is not useful.

**SVC does not scale.** Its cost grows between the square and the cube of the number of rows. Doubling the data can multiply the time by four to eight.

**A chatbox can damage trust.** Asked for "average energy during the night shift", the assistant answers that it did not understand "during, night, shift", instead of giving the overall average.

## Measured response times

Synthetic table, 200,000 rows and 8 columns (9.7 MB CSV), on your computer:

| Operation | Time |
|---|---|
| Load and detect types | 5.3 s |
| Full profile | 0.4 s |
| Replay a 3-step recipe | 0.15 s |
| Filter and group by month | 0.10 s |
| Linear regression | 0.6 s |
| Logistic regression | 1.7 s |

| SVC (RBF), training rows | Training time |
|---|---|
| 1,600 | 0.05 s |
| 3,200 | 0.10 s |
| 6,400 | 0.24 s |
| 12,800 | 0.70 s |

Loading is the slowest step because every distinct value is checked before a column is converted. Profiles and cleaned data are kept in memory, so they are not recomputed at each click.

## Risks

| Risk | Level | What to do |
|---|---|---|
| You cannot explain a function in the defense | High | Read `ARCHITECTURE.md`, then change one thing yourself in each module |
| Incomplete prompt report | High | Keep `prompt_history.md` complete: real prompts, your changes and test evidence |
| Windows blocks a library | Seen on your computer | Use Anaconda. In your other Python 3.14, Windows Application Control blocks a scikit-learn file |
| The jury brings a strange file | Medium | Reading options cover separator, decimal mark, date order and missing markers. Practise with a few files from the internet |
| Very large files | Low | Everything is in memory. Uploads are limited to 200 MB |

## What I added

- Lineage bar, health score with a visible formula, and cleaning recipes that can be saved and replayed
- Comparison with a naive rule, and a plain verdict when a model is not useful
- What-if predictions, with a warning outside the range seen in training
- Model comparison limited to runs that share exactly the same test rows
- Colour-blind-safe palette, with colours that do not change when you filter

## What I left out, and why

- **Joining several tables.** Useful, but it needs a relationship editor. Best candidate for a version 2.
- **Clicking a chart to filter the others.** Attractive in a demonstration; the side filters already cover the requirement.
- **A real language model in the chat.** It needs a paid key and sends information outside the computer. The code is ready for it: only `translate()` in `assistant.py` would be replaced.
- **Clustering and deep learning.** Optional or absent in the PDF, and every extra feature is one more thing to defend.
