"""
Practice 01: Exploratory Data Analysis (EDA) on data/gallstone.csv
Run: ./venv/bin/python learn/practice/01_explore_gallstone_data.py
"""

from pathlib import Path
import numpy as np
import pandas as pd


def main():
    data_path = Path(__file__).resolve().parents[2] / "data" / "gallstone.csv"
    df = pd.read_csv(data_path)

    print("=" * 65)
    print("1. DATASET SHAPE & DATA QUALITY")
    print("=" * 65)
    print(f"Rows (patients): {df.shape[0]}")
    print(f"Total columns  : {df.shape[1]} (1 target + {df.shape[1] - 1} features)")
    print(f"Missing values : {df.isnull().sum().sum()}")
    print(f"Duplicate rows : {df.duplicated().sum()}")

    print("\n" + "=" * 65)
    print("2. TARGET CLASS BALANCE (Gallstone Status)")
    print("=" * 65)
    counts = df["Gallstone Status"].value_counts().sort_index()
    for cls, cnt in counts.items():
        pct = 100.0 * cnt / len(df)
        print(f"  Class {cls}: {cnt:3d} patients ({pct:.1f}%)")

    X = df.drop(columns=["Gallstone Status"])

    print("\n" + "=" * 65)
    print("3. HIGHLY CORRELATED FEATURE PAIRS (|r| > 0.90)")
    print("=" * 65)
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    pairs = []
    for col in upper.columns:
        for row in upper.index:
            val = upper.loc[row, col]
            if pd.notna(val) and val > 0.90:
                pairs.append((row, col, val))
    pairs.sort(key=lambda x: x[2], reverse=True)
    for f1, f2, r in pairs:
        print(f"  {f1}  <-->  {f2}  (|r| = {r:.3f})")
    print(f"Total pairs with |r| > 0.90: {len(pairs)}")

    print("\n" + "=" * 65)
    print("4. TOP 10 FEATURES WITH MOST IQR OUTLIERS (1.5 * IQR Rule)")
    print("=" * 65)
    outlier_counts = []
    for col in X.columns:
        q1 = X[col].quantile(0.25)
        q3 = X[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper_b = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((X[col] < lower) | (X[col] > upper_b)).sum())
        if n_out > 0:
            outlier_counts.append((col, n_out))
    outlier_counts.sort(key=lambda x: x[1], reverse=True)
    for col, n_out in outlier_counts[:10]:
        print(f"  {col:42s}: {n_out:3d} outliers")


if __name__ == "__main__":
    main()
