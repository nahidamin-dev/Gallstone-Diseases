"""
Practice 02: Step-by-Step Comparison — Baseline vs. Preprocessed vs. Tuned XGBoost
Run: ./venv/bin/python learn/practice/02_compare_algorithms_step_by_step.py
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


def leakage_free_preprocess(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Fit IQR bounds, correlation filter (>0.90), and StandardScaler strictly on X_train."""
    X_tr = X_train.copy()
    X_te = X_test.copy()

    # 1. IQR Outlier Capping (learned ONLY from X_train)
    for col in X_tr.columns:
        q1 = X_tr[col].quantile(0.25)
        q3 = X_tr[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        X_tr[col] = X_tr[col].clip(lower=lower, upper=upper)
        X_te[col] = X_te[col].clip(lower=lower, upper=upper)

    # 2. Correlation Filter (> 0.90 learned ONLY from X_train)
    corr = X_tr.corr().abs()
    upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > 0.90)]
    X_tr = X_tr.drop(columns=to_drop)
    X_te = X_te.drop(columns=to_drop)

    # 3. Standardization (fit ONLY on X_train)
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_te_scaled = scaler.transform(X_te)

    return X_tr_scaled, X_te_scaled, X_tr.columns.tolist(), to_drop


def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="accuracy").mean()
    model.fit(X_tr, y_tr)
    train_acc = accuracy_score(y_tr, model.predict(X_tr))
    y_pred = model.predict(X_te)
    test_acc = accuracy_score(y_te, y_pred)
    prec = precision_score(y_te, y_pred, zero_division=0)
    rec = recall_score(y_te, y_pred, zero_division=0)
    f1 = f1_score(y_te, y_pred, zero_division=0)
    print(
        f"{name:28s} | Train={train_acc:.4f} | 5-Fold CV={cv_acc:.4f} | "
        f"Test Acc={test_acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}"
    )


def main():
    data_path = Path(__file__).resolve().parents[2] / "data" / "gallstone.csv"
    df = pd.read_csv(data_path)
    X = df.drop(columns=["Gallstone Status"])
    y = df["Gallstone Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print("=== STAGE 1: RAW DATA BASELINE (Before Preprocessing) ===")
    evaluate("Decision Tree (Raw)", DecisionTreeClassifier(random_state=42), X_train, y_train, X_test, y_test)
    evaluate("Logistic Reg. (Raw)", LogisticRegression(max_iter=1000, random_state=42), X_train, y_train, X_test, y_test)
    evaluate("XGBoost Default (Raw)", XGBClassifier(eval_metric="logloss", random_state=42), X_train, y_train, X_test, y_test)

    X_tr_p, X_te_p, kept_cols, dropped_cols = leakage_free_preprocess(X_train, X_test)
    print(f"\n=== STAGE 2: AFTER LEAKAGE-FREE PREPROCESSING (Kept {len(kept_cols)} features, Dropped {len(dropped_cols)}) ===")
    evaluate("Decision Tree (Preproc)", DecisionTreeClassifier(random_state=42), X_tr_p, y_train, X_te_p, y_test)
    evaluate("Logistic Reg. (Preproc)", LogisticRegression(max_iter=1000, random_state=42), X_tr_p, y_train, X_te_p, y_test)
    evaluate("SGD Classifier (Preproc)", SGDClassifier(loss="log_loss", random_state=42), X_tr_p, y_train, X_te_p, y_test)
    evaluate("Random Forest (Preproc)", RandomForestClassifier(random_state=42), X_tr_p, y_train, X_te_p, y_test)
    evaluate("Gradient Boost (Preproc)", GradientBoostingClassifier(random_state=42), X_tr_p, y_train, X_te_p, y_test)
    evaluate("XGBoost Default (Preproc)", XGBClassifier(eval_metric="logloss", random_state=42), X_tr_p, y_train, X_te_p, y_test)

    print("\n=== STAGE 3: PAPER'S TUNED XGBOOST (max_depth=3, n_estimators=200, lr=0.2, subsample=0.8) ===")
    tuned_xgb = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.2,
        subsample=0.8,
        colsample_bytree=1.0,
        eval_metric="logloss",
        random_state=42,
    )
    evaluate("XGBoost Tuned (Paper Params)", tuned_xgb, X_tr_p, y_train, X_te_p, y_test)


if __name__ == "__main__":
    main()
