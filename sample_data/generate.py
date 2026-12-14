"""Create the three demonstration datasets. The data is synthetic, not real.

Each file has deliberate defects (gaps, duplicates, untidy text, outliers) so
that the cleaning page has something to do. Run: python sample_data/generate.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def sales(rng: np.random.Generator, n: int = 900) -> pd.DataFrame:
    price = {"Laptop": 890, "Phone": 540, "Headset": 75, "Monitor": 230, "Keyboard": 45}
    product = rng.choice(list(price), n, p=[0.15, 0.25, 0.25, 0.15, 0.2])
    units = rng.poisson(3, n) + 1
    unit_price = np.round([price[p] for p in product] * rng.normal(1, 0.06, n), 2)
    discount = rng.choice([0, 5, 10, 15, 20], n, p=[0.45, 0.2, 0.2, 0.1, 0.05]).astype(float)
    df = pd.DataFrame({
        "order_id": np.arange(10001, 10001 + n),
        "order_date": (pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 365, n)), unit="D")).strftime("%Y-%m-%d"),
        "region": rng.choice(["North", "South", "East", "West"], n, p=[0.35, 0.2, 0.25, 0.2]),
        "product": product, "units": units, "unit_price": unit_price, "discount_pct": discount,
        "revenue": np.round(units * unit_price * (1 - discount / 100), 2),
        "returned": rng.random(n) < 0.04 + 0.006 * discount,
    })
    df.loc[rng.choice(n, 45, replace=False), "discount_pct"] = np.nan
    df.loc[rng.choice(n, 20, replace=False), "region"] = np.nan
    untidy = rng.choice(df.index[df["region"] == "North"], 15, replace=False)
    df.loc[untidy, "region"] = " north "
    return pd.concat([df, df.sample(12, random_state=1)], ignore_index=True)


def education(rng: np.random.Generator, n: int = 420) -> pd.DataFrame:
    hours, attendance = rng.gamma(4, 2.2, n).round(1), np.clip(rng.normal(80, 12, n), 30, 100).round(0)
    previous = np.clip(rng.normal(11.5, 2.8, n), 2, 20).round(1)
    tutoring = rng.choice(["Yes", "No"], n, p=[0.3, 0.7])
    score = 0.35 * hours + 0.055 * attendance + 0.45 * previous + 0.8 * (tutoring == "Yes") - 2.6 + rng.normal(0, 1.5, n)
    final = np.clip(score, 0, 20).round(1)
    df = pd.DataFrame({
        "student_code": [f"{i:05d}" for i in range(1, n + 1)],
        "programme": rng.choice(["Computer Science", "Civil Engineering", "Electronics", "Mathematics"], n),
        "study_hours": hours, "attendance_pct": attendance, "previous_grade": previous, "tutoring": tutoring,
        "final_grade": final, "outcome": np.where(final >= 10, "Pass", "Fail"),
    })
    df.loc[rng.choice(n, 25, replace=False), "study_hours"] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "attendance_pct"] = np.nan
    return pd.concat([df, df.sample(6, random_state=1)], ignore_index=True)


def sensors(rng: np.random.Generator, n: int = 1500) -> pd.DataFrame:
    load = np.clip(55 + 25 * np.sin(np.arange(n) * 2 * np.pi / 24) + rng.normal(0, 8, n), 5, 100)
    wear = np.linspace(0, 1, n)
    temperature = 35 + 0.38 * load + 6 * wear + rng.normal(0, 2, n)
    vibration = 1.2 + 0.018 * load + 1.6 * wear**2 + rng.gamma(2, 0.15, n)
    pressure = 6 - 0.6 * wear + rng.normal(0, 0.18, n)
    risk = 0.09 * (temperature - 60) + 1.5 * (vibration - 3)
    state = np.select([risk > 1.9, risk > 0.6], ["fault", "warning"], "normal")
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-05", periods=n, freq="h").strftime("%d/%m/%Y %H:%M"),
        "machine": rng.choice(["M-01", "M-02", "M-03"], n), "load_pct": load.round(1), "temperature_c": temperature.round(2),
        "vibration_mm_s": vibration.round(3), "pressure_bar": pressure.round(2),
        "energy_kwh": (4 + 0.22 * load + 0.05 * temperature + rng.normal(0, 0.9, n)).round(2), "state": state,
    })
    df.loc[rng.choice(n, 30, replace=False), "pressure_bar"] = np.nan
    df.loc[rng.choice(n, 5, replace=False), "temperature_c"] = 999.0  # sensor fault code
    return df


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    sales(rng).to_csv(HERE / "sales.csv", index=False)
    education(rng).to_excel(HERE / "education.xlsx", index=False, sheet_name="Students")
    sensors(rng).to_csv(HERE / "sensors.csv", index=False, sep=";", decimal=",")  # European format on purpose
    print("Created sales.csv, education.xlsx and sensors.csv")
