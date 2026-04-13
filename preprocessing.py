"""
preprocessing.py
=================
Dengue Outbreak Risk Prediction Project
----------------------------------------
Reshapes the wide-format India dengue CSV into a long-format analytical dataset.
Engineers features: growth rate, moving average, simulated environmental variables,
region zone, and risk labels (Low / Medium / High).
"""

import pandas as pd
import numpy as np
import os

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, "data", "dengue_cases_in_india.csv")
OUT_PATH = os.path.join(BASE_DIR, "data", "processed_dengue.csv")

# ─── 1. Region Mapping ────────────────────────────────────────────────────────
REGION_MAP = {
    "Andhra Pradesh": "South", "Arunachal Pradesh": "NorthEast", "Assam": "NorthEast",
    "Bihar": "East", "Chattisgarh": "Central", "Goa": "West", "Gujarat": "West",
    "Haryana": "North", "Himachal Pradesh": "North", "J & K": "North",
    "Jharkhand": "East", "Karnataka": "South", "Kerala": "South",
    "Lakshadweep": "UT", "Madhya Pradesh": "Central", "Meghalaya": "NorthEast",
    "Maharashtra": "West", "Manipur": "NorthEast", "Mizoram": "NorthEast",
    "Nagaland": "NorthEast", "Odisha": "East", "Punjab": "North",
    "Rajasthan": "North", "Sikkim": "NorthEast", "Tamil Nadu": "South",
    "Tripura": "NorthEast", "Telangana": "South", "Uttar Pradesh": "North",
    "Uttrakhand": "North", "West Bengal": "East", "A& N Island": "UT",
    "Chandigarh": "UT", "Delhi": "North", "D&N Haveli": "UT",
    "Daman & Diu": "UT", "Puduchery": "South",
}

# Approximate population density (persons/km²) from Census 2011 — realistic values
POP_DENSITY_MAP = {
    "Andhra Pradesh": 308, "Arunachal Pradesh": 17, "Assam": 397,
    "Bihar": 1102, "Chattisgarh": 189, "Goa": 394, "Gujarat": 308,
    "Haryana": 573, "Himachal Pradesh": 123, "J & K": 124,
    "Jharkhand": 414, "Karnataka": 319, "Kerala": 859,
    "Lakshadweep": 2013, "Madhya Pradesh": 236, "Meghalaya": 132,
    "Maharashtra": 365, "Manipur": 122, "Mizoram": 52,
    "Nagaland": 119, "Odisha": 269, "Punjab": 550,
    "Rajasthan": 201, "Sikkim": 86, "Tamil Nadu": 555,
    "Tripura": 350, "Telangana": 312, "Uttar Pradesh": 828,
    "Uttrakhand": 189, "West Bengal": 1029, "A& N Island": 46,
    "Chandigarh": 9252, "Delhi": 11297, "D&N Haveli": 698,
    "Daman & Diu": 2169, "Puduchery": 2598,
}

# Typical annual rainfall (mm) — India Meteorological Department estimates
RAINFALL_BASE = {
    "NorthEast": 2500, "East": 1500, "South": 1100, "West": 900,
    "Central": 1000, "North": 700, "UT": 600,
}

# Mean temperature (°C) for dengue season (Jul–Oct)
TEMPERATURE_BASE = {
    "NorthEast": 27, "East": 30, "South": 32, "West": 33,
    "Central": 31, "North": 29, "UT": 28,
}

# ─── 2. Load & Reshape ────────────────────────────────────────────────────────
def load_and_reshape(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)

    # Clean column names
    raw.columns = [c.strip() for c in raw.columns]

    # Drop last empty row if any
    raw = raw.dropna(subset=["States"])

    years = [2019, 2020, 2021, 2022, 2023, 2024]
    records = []

    for _, row in raw.iterrows():
        state = str(row["States"]).strip().replace("*", "").strip()
        for yr in years:
            cases_col = f"{yr}_Cases" if yr < 2024 else "2024*_Cases"
            deaths_col = f"{yr}_Deaths" if yr < 2024 else "2024*_Deaths"

            cases_val = str(row.get(cases_col, "0")).strip().replace("NR", "").replace("*", "").strip()
            deaths_val = str(row.get(deaths_col, "0")).strip().replace("NR", "").replace("*", "").strip()

            cases = float(cases_val) if cases_val not in ("", "nan") else np.nan
            deaths = float(deaths_val) if deaths_val not in ("", "nan") else np.nan

            records.append({"State": state, "Year": yr, "Cases": cases, "Deaths": deaths})

    df = pd.DataFrame(records)
    return df


# ─── 3. Clean ─────────────────────────────────────────────────────────────────
def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Sort so forward-fill is meaningful
    df = df.sort_values(["State", "Year"]).reset_index(drop=True)

    # Fill NaN cases/deaths with forward fill within each state, then 0
    df["Cases"] = df.groupby("State")["Cases"].transform(lambda x: x.ffill().bfill().fillna(0))
    df["Deaths"] = df.groupby("State")["Deaths"].transform(lambda x: x.ffill().bfill().fillna(0))

    # 2024 is partial year; scale up to full-year estimate (*2.5 months multiplier ≈ 12/4.7)
    df.loc[df["Year"] == 2024, "Cases"] = (df.loc[df["Year"] == 2024, "Cases"] * 2.5).round(0)
    df.loc[df["Year"] == 2024, "Deaths"] = (df.loc[df["Year"] == 2024, "Deaths"] * 2.5).round(0)

    return df


# ─── 4. Feature Engineering ───────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- Region & Population density ---
    df["Region"] = df["State"].map(REGION_MAP).fillna("UT")
    df["PopDensity"] = df["State"].map(POP_DENSITY_MAP).fillna(300)

    # --- Cases per 1000 pop density (relative burden) ---
    df["CasesPer1000Density"] = (df["Cases"] / (df["PopDensity"] + 1)) * 1000

    # --- Death rate ---
    df["DeathRate"] = df["Deaths"] / (df["Cases"] + 1)

    # --- Case growth rate (YoY % change) ---
    df = df.sort_values(["State", "Year"])
    df["CaseGrowthRate"] = df.groupby("State")["Cases"].pct_change() * 100
    df["CaseGrowthRate"] = df["CaseGrowthRate"].fillna(0).clip(-200, 500)  # cap extremes

    # --- 2-year moving average ---
    df["MovingAvgCases"] = (
        df.groupby("State")["Cases"]
        .transform(lambda x: x.rolling(window=2, min_periods=1).mean())
    )

    # --- Simulate environmental features (fixed seed for reproducibility) ---
    rng = np.random.default_rng(seed=42)

    def simulate_env(row):
        region = row["Region"]
        year = row["Year"]
        base_rain = RAINFALL_BASE.get(region, 900)
        base_temp = TEMPERATURE_BASE.get(region, 30)
        # Year-to-year variation ±10%
        year_factor = 1 + rng.uniform(-0.10, 0.10)
        rainfall = round(base_rain * year_factor, 1)
        temperature = round(base_temp + rng.uniform(-2, 2), 1)
        humidity = round(min(95, 50 + (rainfall / 100) + rng.uniform(-5, 5)), 1)
        return pd.Series([rainfall, temperature, humidity])

    df[["Rainfall_mm", "Temperature_C", "Humidity_pct"]] = df.apply(simulate_env, axis=1)

    # --- Region zone encoding ---
    region_order = {"South": 0, "East": 1, "NorthEast": 2, "West": 3, "Central": 4, "North": 5, "UT": 6}
    df["RegionCode"] = df["Region"].map(region_order).fillna(6)

    # --- Previous year cases ---
    df["PreviousCases"] = df.groupby("State")["Cases"].shift(1).fillna(0)

    return df


# ─── 5. Risk Labeling ─────────────────────────────────────────────────────────
def assign_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Risk = Low / Medium / High based on CasesPer1000Density quantile-based thresholds
    and DeathRate. Uses dataset-driven thresholds for a balanced split.
    """
    df = df.copy()

    # Compute quantile thresholds from the data
    q33 = df["CasesPer1000Density"].quantile(0.33)
    q67 = df["CasesPer1000Density"].quantile(0.67)

    def label(row):
        burden = row["CasesPer1000Density"]
        dr = row["DeathRate"]
        # Escalate if death rate is meaningful
        if burden >= q67 or dr > 0.02:
            return "High"
        elif burden >= q33 or dr > 0.005:
            return "Medium"
        else:
            return "Low"

    df["RiskLevel"] = df.apply(label, axis=1)
    return df


# ─── 6. Main ─────────────────────────────────────────────────────────────────
def run_preprocessing():
    print("=" * 60)
    print("  DENGUE OUTBREAK — PREPROCESSING")
    print("=" * 60)

    df = load_and_reshape(RAW_PATH)
    print(f"[1] Loaded & reshaped: {df.shape[0]} rows, {df.shape[1]} cols")

    df = clean(df)
    print(f"[2] Cleaned data. NaN counts:\n{df[['Cases','Deaths']].isnull().sum().to_string()}")

    df = engineer_features(df)
    print(f"[3] Engineered features. Columns: {list(df.columns)}")

    df = assign_risk(df)
    print(f"[4] Risk label distribution:\n{df['RiskLevel'].value_counts().to_string()}")

    df.to_csv(OUT_PATH, index=False)
    print(f"\n[OK] Saved processed dataset -> {OUT_PATH}")
    print(f"     Shape: {df.shape}")

    return df


if __name__ == "__main__":
    run_preprocessing()
