# Module 04: Bias–Variance Tradeoff, Evaluation Metrics, CV & Tuning

Training a model is only 30% of Machine Learning. **Evaluating it honestly and tuning it without overfitting** is the other 70%—and it is what separates real ML researchers from hobbyists.

---

## 1. The Core Mental Model: Bias–Variance Tradeoff

Every ML error comes from two opposing failure modes:

| Failure Mode | What It Means | Real-Life Analogy | Example in Your Paper |
|---|---|---|---|
| **Underfitting (High Bias)** | Model is too simple to capture real patterns. Low train score, low test score. | Studying only the table of contents before an exam. | Naïve Bayes (`75.00%`) assuming features are independent. |
| **Overfitting (High Variance)** | Model memorizes training noise instead of general patterns. ~100% train score, poor test score. | Memorizing exact practice-exam answers word-for-word, then failing slightly reworded questions. | Single Decision Tree (`62.50%`). |
| **Sweet Spot (Regularized)** | Captures real signal while ignoring noise. High CV & high test score. | Understanding underlying concepts and passing unseen exam questions. | **Tuned XGBoost (`max_depth=3`, `subsample=0.8`) $\rightarrow$ `89.06%`**. |

---

## 2. Confusion Matrix & Medical Classification Metrics

When your classifier predicts on unseen test patients, every prediction falls into one of 4 buckets:

| | **Predicted: Gallstone (1)** | **Predicted: No Gallstone (0)** |
|---|---|---|
| **Actual: Gallstone (1)** | **TP (True Positive)** — Caught sick patient | **FN (False Negative)** — **Missed sick patient (DANGEROUS!)** |
| **Actual: No Gallstone (0)** | **FP (False Positive)** — False alarm (extra ultrasound) | **TN (True Negative)** — Correctly cleared healthy patient |

### The 4 Metrics in Your Paper (Section III-D)
1. **Accuracy** $= \frac{TP + TN}{TP + TN + FP + FN}$ — Overall % correct. Valid here because your dataset is balanced (161 vs. 168).
2. **Precision** $= \frac{TP}{TP + FP}$ — *"When my model predicts Gallstone, how often is it right?"* (Tuned XGB: **87.88%**).
3. **Recall (Sensitivity)** $= \frac{TP}{TP + FN}$ — *"Out of all actual Gallstone patients, how many did my model catch?"* (Tuned XGB: **90.63%**).
4. **F1-Score** $= 2 \times \frac{\text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$ — Harmonic mean balancing both (Tuned XGB: **89.23%**).

> **Clinical Insight (Great for Conference Q&A!):**
> In medicine, a **False Negative (FN)** is far worse than a False Positive (FP). Missing a gallstone patient can lead to acute inflammation or biliary obstruction; a false alarm simply triggers a confirming abdominal ultrasound. That is why **90.63% Recall** is the standout clinical metric of your tuned XGBoost model!

---

## 3. Why 5-Fold Stratified Cross-Validation Matters

With 329 total patients, an 80/20 split leaves only **66 patients** in the test set. One lucky or unlucky split can swing accuracy by ±3–5%.

**5-Fold Stratified Cross-Validation** solves this:
1. Splits the training data into 5 equal chunks ("folds"), preserving the 50/50 class ratio in each fold.
2. Runs 5 rounds: each round trains on 4 folds (80%) and validates on the remaining 1 fold (20%).
3. Averages Accuracy, Precision, Recall, and F1 across all 5 folds.

```text
Fold 1: [ VAL ] [train] [train] [train] [train]  -> Score 1
Fold 2: [train] [ VAL ] [train] [train] [train]  -> Score 2
Fold 3: [train] [train] [ VAL ] [train] [train]  -> Score 3
Fold 4: [train] [train] [train] [ VAL ] [train]  -> Score 4
Fold 5: [train] [train] [train] [train] [ VAL ]  -> Score 5
                                        Average  -> Reliable Generalization Score
```

---

## 4. Hyperparameter Tuning (`GridSearchCV`)

- **Parameters** are learned *by the model* during `.fit()` (e.g., tree split thresholds, logistic regression weights).
- **Hyperparameters** are configuration knobs *you set* before `.fit()` (e.g., `max_depth`, `learning_rate`, `n_estimators`).

**Grid Search** tests every combination in your search space using 5-fold CV on the training set (never touching the test set!) and picks the combination with the highest average CV score:
- Baseline XGBoost (raw data): **85.93%**
- After Preprocessing: **87.50%**
- After Grid Search Tuning (`n_estimators=200`, `max_depth=3`, `learning_rate=0.2`, `subsample=0.8`, `colsample_bytree=1.0`): **89.06%**

---

## Hands-On Practice
Run the step-by-step comparison script to see Baseline vs. Preprocessed vs. Tuned XGBoost live:
```bash
./venv/bin/python learn/practice/02_compare_algorithms_step_by_step.py
```

**Next:** Open [05_explainable_ai_shap_and_lime.md](05_explainable_ai_shap_and_lime.md) to open the "black box" with SHAP and LIME!
