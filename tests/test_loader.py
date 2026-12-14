import io
import json
import sqlite3

import pandas as pd
import pytest

from conftest import load_sample
from pybi.core.loader import LoadOptions, list_tables, load
from pybi.core.profiling import schema
from pybi.errors import PyBIError


def csv(text, **options):
    return load("t.csv", text.encode(), LoadOptions(**options))


def test_three_domains_get_the_right_types():
    assert schema(load_sample("sales").df) == {
        "order_id": "numeric", "order_date": "datetime", "region": "categorical", "product": "categorical", "units": "numeric",
        "unit_price": "numeric", "discount_pct": "numeric", "revenue": "numeric", "returned": "boolean"}
    education = schema(load_sample("education").df)
    assert education["student_code"] == "categorical" and education["final_grade"] == "numeric"
    sensors = schema(load_sample("sensors").df)
    assert sensors["timestamp"] == "datetime" and sensors["vibration_mm_s"] == "numeric"


def test_leading_zeros_and_huge_integers_are_not_damaged():
    df = csv("code,big,gap\n00123,9007199254740993,9007199254740993\n00007,1,\n").df
    assert df["code"].tolist() == ["00123", "00007"]
    assert df["big"].tolist() == [9007199254740993, 1]  # a float would give ...992
    assert df["gap"].iloc[0] == "9007199254740993"  # gaps force floats, so it stays text


def test_decimal_comma_thousands_and_ambiguity():
    assert csv("a;b\n1,5;x\n2,25;y\n").df["a"].tolist() == [1.5, 2.25]
    assert csv('a\n"1,234,567"\n"5"\n').df["a"].tolist() == [1234567, 5]
    unclear = csv('a;b\n1,234;x\n5;y\n')
    assert unclear.df["a"].tolist() == ["1,234", "5"] and "ambiguous" in unclear.notes[0]
    assert csv("a;b\n1,234;x\n5;y\n", decimal=",").df["a"].tolist() == [1.234, 5.0]
    assert csv("a;b\n1,234;x\n5;y\n", decimal=".").df["a"].tolist() == [1234, 5]


def test_dates_are_not_guessed():
    assert csv("d\n25/03/2024\n01/04/2024\n").df["d"].tolist() == [pd.Timestamp("2024-03-25"), pd.Timestamp("2024-04-01")]
    assert csv("d\n03/25/2024\n").df["d"].tolist() == [pd.Timestamp("2024-03-25")]
    unclear = csv("d\n03/04/2024\n")
    assert unclear.df["d"].tolist() == ["03/04/2024"] and "ambiguous" in unclear.notes[0]
    assert csv("d\n03/04/2024\n", date_order="day").df["d"].iloc[0] == pd.Timestamp("2024-04-03")
    assert csv("d\n2024-02-30\n").df["d"].tolist() == ["2024-02-30"]  # not a real day
    assert csv("d\n2024-01-01T10:00:00+02:00\n").df["d"].iloc[0] == pd.Timestamp("2024-01-01 08:00")


def test_none_is_a_value_but_na_is_missing():
    df = csv("a,b\nNone,1\nNA,2\n").df
    assert df["a"].iloc[0] == "None" and pd.isna(df["a"].iloc[1])


def test_one_bad_value_keeps_the_column_as_text():
    assert csv("a\n1\n2\nabc\n").df["a"].tolist() == ["1", "2", "abc"]


def test_headers_are_made_unique():
    assert list(csv("a,a,\n1,2,3\n").df.columns) == ["a", "a_2", "column_3"]


@pytest.mark.parametrize("name, data", [
    ("x.csv", b""), ("x.csv", b"  \n "), ("x.csv", b"only,header\n"), ("x.exe", b"abc"), ("x.xlsx", b"not a workbook"),
    ("x.csv", b"a,b\n1,2\n1,2,3\n"), ("x.csv", b"a\x00b"), ("x.json", b"{bad"), ("x.json", b"[1,2]"), ("x.parquet", b"zzz"),
    ("x.db", b"zzz"),
])
def test_bad_files_give_a_clear_error(name, data):
    with pytest.raises(PyBIError):
        load(name, data)


def test_every_format_gives_the_same_table():
    source = pd.DataFrame({"n": [1, 2, 3], "x": [0.1, 0.2, None], "t": ["a", None, "c"], "ok": [True, False, True]})
    files = {"t.csv": source.to_csv(index=False).encode(), "t.tsv": source.to_csv(index=False, sep="\t").encode()}
    files["t.json"] = json.dumps(json.loads(source.to_json(orient="records"))).encode()
    files["t.jsonl"] = source.to_json(orient="records", lines=True).encode()
    for name, write in (("t.xlsx", source.to_excel), ("t.parquet", source.to_parquet)):
        buffer = io.BytesIO()
        write(buffer, index=False)
        files[name] = buffer.getvalue()
    for name, data in files.items():
        df = load(name, data).df
        assert df["n"].tolist() == [1, 2, 3], name
        assert df["x"].iloc[:2].tolist() == [0.1, 0.2] and pd.isna(df["x"].iloc[2]), name
        assert df["t"].iloc[0] == "a" and pd.isna(df["t"].iloc[1]), name
        assert schema(df) == {"n": "numeric", "x": "numeric", "t": "categorical", "ok": "boolean"}, name


def test_sqlite_tables():
    con = sqlite3.connect(":memory:")
    con.execute('CREATE TABLE "my table" (a INTEGER, b TEXT)')
    con.execute("""INSERT INTO "my table" VALUES (1, 'x'), (2, NULL)""")
    data = con.serialize()
    assert list_tables("t.db", data) == ["my table"]
    assert load("t.db", data).df["a"].tolist() == [1, 2]
