"""
Practice 03: Interactive XGBoost + Confusion Matrix + SHAP & LIME Patient Playground
Run: ./venv/bin/python learn/practice/03_xgboost_shap_lime_playground.py --patient 0
"""

import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import shap
import lime.lime_tabular
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


def preprocess(X_train: pd.DataFrame, X_test: pd.DataFrame):
    X_tr, X_te = X_train.copy(), X_test.copy()
    for col in X_tr.columns:
        q1, q3 = X_tr[col].quantile(0.25), X_tr[col].quantile(0.75)
        iqr = q3 - q1
        X_tr[col] = X_tr[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
        X_te[col] = X_te[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    corr = X_tr.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > 0.90)]
    X_tr, X_te = X_tr.drop(columns=to_drop), X_te.drop(columns=to_drop)

    scaler = StandardScaler()
    return scaler.fit_transform(X_tr), scaler.transform(X_te), X_tr.columns.tolist()


def main():
    parser = argparse.ArgumentParser(description="Inspect Tuned XGBoost, SHAP, and LIME for any test patient.")
    parser.add_argument("--patient", type=int, default=0, help="Test patient index (0..63)")
    args = parser.parse_args()

    data_path = Path(__file__).resolve().parents[2] / "data" / "gallstone.csv"
    df = pd.read_csv(data_path)
    X = df.drop(columns=["Gallstone Status"])
    y = df["Gallstone Status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_tr_p, X_te_p, feature_names = preprocess(X_train, X_test)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.2,
        subsample=0.8,
        colsample_bytree=1.0,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_tr_p, y_train)
    y_pred = model.predict(X_te_p)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    print("=" * 65)
    print("1. TUNED XGBOOST TEST PERFORMANCE & CONFUSION MATRIX")
    print("=" * 65)
    print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-Score : {f1_score(y_test, y_pred):.4f}")
    print(f"  Confusion Matrix -> TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    print("\n" + "=" * 65)
    print("2. TOP 10 GLOBAL BIOMARKERS (SHAP Mean |SHAP Value|)")
    print("=" * 65)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_te_p)
    mean_abs = np.abs(shap_vals).mean(axis=0)
    ranked = sorted(zip(feature_names, mean_abs), key=lambda x: x[1], reverse=True)
    for rank, (feat, val) in enumerate(ranked[:10], start=1):
        print(f"  {rank:2d}. {feat:42s} | mean(|SHAP|) = {val:.4f}")

    idx = max(0, min(args.patient, len(X_te_p) - 1))
    probs = model.predict_proba(X_te_p[idx:idx + 1])[0]
    actual = int(y_test.iloc[idx])
    pred = int(y_pred[idx])

    print("\n" + "=" * 65)
    print(f"3. LOCAL PATIENT EXPLANATION (LIME) — Test Patient #{idx}")
    print("=" * 65)
    print(f"  Actual Label: {actual} | Predicted: {pred} | P(Class 0)={probs[0]:.3f}, P(Class 1)={probs[1]:.3f}")
    lime_exp = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_tr_p,
        feature_names=feature_names,
        class_names=["Class 0", "Class 1"],
        mode="classification",
        random_state=42,
    )
    exp = lime_exp.explain_instance(X_te_p[idx], model.predict_proba, num_features=8)
    print("  Top 8 Local Feature Contributions (+ pushes toward Class 1, - pushes toward Class 0):")
    for rule, weight in exp.as_list():
        direction = "+" if weight >= 0 else "-"
        print(f"    [{direction}] {weight:+.4f}  |  {rule}")


if __name__ == "__main__":
    main()
