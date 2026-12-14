"""Answer questions about the data without an internet connection.

A question is translated into a `Query`, and the query is computed by
`metrics.py`. The translator never produces a number itself. When it does not
recognise part of a question it says so instead of answering something else.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

import pandas as pd

from pybi.core import metrics, parsing
from pybi.core.charts import ChartSpec
from pybi.core.filters import Filter, mask
from pybi.core.insights import correlations, observations
from pybi.core.profiling import CATEGORICAL, DATETIME, NUMERIC, overview, quality_warnings, schema, semantic_type
from pybi.errors import PyBIError

# Words (English and French, without accents) for each calculation.
SYNONYMS = {
    "mean": "average mean avg moyenne moyen",
    "sum": "sum total somme",
    "median": "median mediane",
    "min": "minimum min lowest smallest minimal earliest",
    "max": "maximum max highest largest biggest maximal latest",
    "std dev": "deviation std ecart-type",
    "distinct count": "distinct unique different",
    metrics.COUNT_ROWS: "count many number rows records combien nombre lignes",
}
WORD_TO_AGGREGATION = {word: agg for agg, words in SYNONYMS.items() for word in words.split()}
FILLER = set(
    "what whats which is are was the a an of in on to do does did for from and with me show give tell find compute calculate "
    "please there have has how it its this that my data dataset table value values column columns between "
    "quel quelle quels quelles est sont la le les de du des un une dans et entre donne moi montre standard each".split()
)
GROUP_WORDS = {"by", "per", "par", "across"}
EXAMPLES = ["how many rows", "missing values", "correlations", "insights", "describe <column>",
            "average <number> by <group>", "top 5 <group> by total <number>", "average <number> where <group> is <value>"]


@dataclass(frozen=True)
class Query:
    """The structured form of a question. This is the only thing that is executed."""

    intent: str  # aggregate, rows, missing, duplicates, correlation, columns, describe, insights, help
    aggregation: str = metrics.COUNT_ROWS
    measure: str | None = None
    group: str | None = None
    top: int | None = None
    ascending: bool = False
    condition: Filter | None = None
    columns: tuple[str, ...] = ()


@dataclass
class Answer:
    text: str
    how: str = ""
    table: pd.DataFrame | None = None
    chart: ChartSpec | None = None
    understood: bool = True


@dataclass
class _Parse:
    """Mentions of columns are replaced with tokens such as '@0' before word analysis."""

    words: list[str]
    columns: list[str] = field(default_factory=list)


def _plain(text: str) -> str:
    """Lower case, no accents, underscores as spaces."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode() or text
    return re.sub(r"[\s_]+", " ", text.casefold()).strip()


def _find_columns(question: str, names: list[str]) -> _Parse:
    text, found = f" {_plain(question)} ", []
    for name in sorted(names, key=lambda n: -len(_plain(n))):  # longest first: 'unit price' before 'price'
        plain = _plain(name)
        if not plain:
            continue
        pattern = rf"(?<![\w@]){re.escape(plain)}(?:s|es)?(?!\w)"
        if re.search(pattern, text):
            text = re.sub(pattern, f" @{len(found)} ", text)
            found.append(name)
    return _Parse(re.findall(r"@\d+|[\w.'-]+", text), found)


def _condition(question: str, df: pd.DataFrame) -> tuple[str, Filter | None]:
    """Extract 'where <column> is <value>' and return the rest of the question."""
    match = re.search(r"\b(?:where|when|ou)\b(.+)$", question, flags=re.IGNORECASE)
    if not match:
        return question, None
    clause = match[1].strip(" ?.!")
    for name in sorted(df.columns, key=lambda n: -len(n)):
        part = re.fullmatch(rf"{re.escape(name)}\s*(?:is|=|==|est)\s*['\"]?(.+?)['\"]?", clause, flags=re.IGNORECASE)
        if not part:
            continue
        if semantic_type(df[name]) in (NUMERIC, DATETIME):
            raise PyBIError(f"'where' works on category columns only. Use a dashboard filter for '{name}'.")
        options = {v.casefold(): v for v in parsing.as_text(df[name]).dropna().unique()}
        wanted = options.get(part[1].strip().casefold())
        if wanted is None:
            raise PyBIError(f"'{part[1]}' is not a value of '{name}'.")
        return question[: match.start()], Filter(name, "category", (wanted,))
    raise PyBIError("I did not understand the condition. Write it as: where <column> is <value>.")


def translate(question: str, df: pd.DataFrame) -> Query:
    """Turn a question into a Query, or raise PyBIError explaining what is unclear."""
    main, condition = _condition(question, df)
    parse = _find_columns(main, list(df.columns))
    words, kinds = parse.words, schema(df)
    plain = {w for w in words if not w.startswith("@")}

    def column_at(word: str) -> str:
        return parse.columns[int(word[1:])]

    simple = {
        "missing": {"missing", "empty", "null", "manquantes", "manquants", "vides"},
        "duplicates": {"duplicate", "duplicates", "duplicated", "doublons"},
        "correlation": {"correlation", "correlations", "correlated", "correlate"},
        "describe": {"describe", "summary", "summarize", "statistics", "stats", "decris"},
        "insights": {"insight", "insights", "interesting"},
        "help": {"help", "aide"},
    }
    for intent, triggers in simple.items():
        if plain & triggers:
            _reject_unknown(plain - triggers - set(WORD_TO_AGGREGATION))
            return Query(intent, condition=condition, columns=tuple(parse.columns))

    top, ascending, aggregation, group, measures = None, False, None, None, []
    unknown, index = set(), 0
    while index < len(words):
        word, following = words[index], words[index + 1] if index + 1 < len(words) else ""
        if word in ("top", "bottom") and not following.isdigit():
            top, ascending = 5, word == "bottom"
        elif word in ("top", "bottom"):
            top, ascending, index = int(following), word == "bottom", index + 1
        elif word in GROUP_WORDS and following.startswith("@") and top is None:
            if group:
                raise PyBIError("I can group by one column at a time. Use the Visualization page for two.")
            group, index = column_at(following), index + 1
        elif word in GROUP_WORDS:
            pass
        elif word.startswith("@"):
            measures.append(column_at(word))
        elif word in WORD_TO_AGGREGATION:
            found = WORD_TO_AGGREGATION[word]
            # 'number of distinct' and 'total number' are one idea, so the weaker word gives way.
            if aggregation in (None, metrics.COUNT_ROWS):
                aggregation = found
            elif found not in (aggregation, metrics.COUNT_ROWS):
                raise PyBIError(f"Ask for one calculation at a time ('{aggregation}' or '{found}').")
        elif word not in FILLER:
            unknown.add(word)
        index += 1
    _reject_unknown(unknown)

    if aggregation is None and not parse.columns and plain & {"columns", "column", "colonnes"}:
        return Query("columns")
    if top is not None and measures:  # "top 5 <group> by <measure>": the first column is the group
        if kinds[measures[0]] in (NUMERIC, DATETIME):
            raise PyBIError("After 'top', name a category column first, for example: top 5 <group> by total <number>.")
        group, measures = measures[0], measures[1:]
        if measures and aggregation is None:
            raise PyBIError(f"Say which calculation to use, for example: top {top} {group} by total {measures[0]}.")
    if aggregation == "sum" and not measures and any(WORD_TO_AGGREGATION.get(w) == metrics.COUNT_ROWS for w in plain):
        aggregation = metrics.COUNT_ROWS  # "total number of rows"
    if len(measures) > 1:
        raise PyBIError(f"I found several columns ({', '.join(measures)}). Ask about one at a time.")
    if aggregation is None and not (top is not None and group):
        raise PyBIError("I did not find a calculation in that question.")
    measure = measures[0] if measures else None
    aggregation = aggregation or metrics.COUNT_ROWS
    if aggregation == metrics.COUNT_ROWS and measure:
        raise PyBIError(f"Do you want 'distinct {measure}' or 'count rows by {measure}'?")
    if aggregation != metrics.COUNT_ROWS and measure is None:
        raise PyBIError(f"Say which column to use for '{aggregation}'.")
    metrics.check(aggregation, measure, kinds)
    return Query("aggregate", aggregation, measure, group, top, ascending, condition)


def _reject_unknown(words: set[str]) -> None:
    unknown = sorted(w for w in words if w not in FILLER and w not in GROUP_WORDS)
    if unknown:
        raise PyBIError(f"I did not understand: {', '.join(unknown)}. I would rather not guess.")


def answer(question: str, df: pd.DataFrame) -> Answer:
    try:
        return run(translate(question, df), df)
    except PyBIError as exc:
        return Answer(f"{exc}\n\nTry for example: " + "; ".join(f"*{e}*" for e in EXAMPLES[:6]) + ".", understood=False)


def run(query: Query, df: pd.DataFrame) -> Answer:
    """Execute a Query. All numbers come from metrics.py or profiling.py."""
    scope = f"{len(df):,} filtered records"
    if query.condition:
        df = df[mask(df, query.condition)]
        scope = f"{len(df):,} records where {query.condition.describe()}"
    if df.empty:
        raise PyBIError("No record matches, so there is nothing to calculate.")
    if query.intent == "help":
        return Answer("You can ask: " + "; ".join(f"*{e}*" for e in EXAMPLES) + ".")
    if query.intent == "columns":
        table = overview(df)[["Column", "Type", "Distinct"]]
        return Answer(f"There are {df.shape[1]} columns.", f"Read from {scope}", table)
    if query.intent == "missing":
        table = overview(df)[["Column", "Missing", "Missing %"]]
        if query.columns:
            table = table[table["Column"].isin(query.columns)]
        return Answer(f"{int(table['Missing'].sum()):,} missing value(s).", f"Counted over {scope}",
                      table.sort_values("Missing", ascending=False))
    if query.intent == "duplicates":
        return Answer(f"{int(df.duplicated().sum()):,} exact duplicate row(s).", f"Compared on all columns over {scope}")
    if query.intent == "insights":
        lines = observations(df) or ["Nothing stands out."]
        lines += [f"**{w.column}**: {w.message}." for w in quality_warnings(df)[:4]]
        return Answer("\n".join(f"- {line}" for line in lines), f"Computed over {scope}")
    if query.intent == "correlation":
        return _correlation(query, df, scope)
    if query.intent == "describe":
        return _describe(query, df, scope)

    label = metrics.measure_label(query.aggregation, query.measure)
    if query.group is None:
        value = metrics.compute(df, query.aggregation, query.measure)
        return Answer(f"{label}: **{metrics.format_value(value)}**", f"{query.aggregation} over {scope}")
    table = metrics.aggregate(df, [query.group], query.aggregation, query.measure)
    value = table.columns[-1]
    table = table.sort_values(value, ascending=query.ascending, kind="stable").reset_index(drop=True)
    total = len(table)
    if query.top:
        table = table.head(query.top)
    first = table.iloc[0]
    edge = "Lowest" if query.ascending else "Highest"
    text = f"{edge} {label}: **{parsing.label_text(first.iloc[0])}** with {metrics.format_value(first.iloc[1])}."
    chart = None
    if not query.condition and not query.ascending:
        chart = ChartSpec("bar", x=query.group, y=query.measure, aggregation=query.aggregation, top_n=query.top or 20)
    return Answer(text, f"{label}, grouped by {query.group} ({total} groups), over {scope}", table, chart)


def _correlation(query: Query, df: pd.DataFrame, scope: str) -> Answer:
    if len(query.columns) == 2:
        a, b = query.columns
        for name in (a, b):
            if semantic_type(df[name]) != NUMERIC:
                return Answer(f"'{name}' is not numeric, so a correlation is not defined.", understood=False)
        pair = df[[a, b]].dropna()
        r = pair[a].corr(pair[b]) if len(pair) >= 3 else float("nan")
        if pd.isna(r):
            return Answer("This correlation is undefined: too few pairs, or a column that does not vary.")
        return Answer(f"Pearson correlation between {a} and {b}: **{r:.3f}**. This does not prove a cause.",
                      f"{len(pair):,} complete pairs out of {scope}", chart=ChartSpec("scatter", x=a, y=b, trend=True))
    if query.columns:
        raise PyBIError("Name two numeric columns, or none to see the strongest pairs.")
    found = correlations(df, minimum=0.0)
    if not found:
        return Answer("There are not enough numeric columns to correlate.")
    table = pd.DataFrame(found[:10], columns=["Column", "With", "r", "Pairs"])
    return Answer("Strongest straight-line relations:", f"Pearson correlation over {scope}", table)


def _describe(query: Query, df: pd.DataFrame, scope: str) -> Answer:
    if not query.columns:
        return Answer(f"{len(df):,} rows and {df.shape[1]} columns.", f"Read from {scope}", overview(df))
    name = query.columns[0]
    row = overview(df[[name]]).iloc[0]
    text = f"**{name}** is {row['Type']}: {row['Distinct']:,} distinct values, {row['Missing']:,} missing."
    if row["Type"] == CATEGORICAL or row["Type"] == "boolean":
        table = metrics.aggregate(df, [name], metrics.COUNT_ROWS).sort_values("Number of rows", ascending=False).head(20)
        return Answer(text, f"Counted over {scope}", table)
    calculations = [a for a in metrics.allowed_aggregations(row["Type"])]
    table = pd.DataFrame({
        "Statistic": calculations,
        "Value": [metrics.format_value(metrics.compute(df, a, name), 4) for a in calculations],
    })
    return Answer(text, f"Computed over {scope}", table)
