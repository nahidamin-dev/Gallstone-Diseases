# Module 02: Data Analysis, Preprocessing & Preventing Data Leakage

Before training a single model, you must **inspect, clean, and transform** your data—without accidentally cheating. In ML, accidental cheating is called **Data Leakage**, and it is the #1 bug software engineers make when starting out.

---

## 1. Understanding Your Dataset (`data/gallstone.csv`)

Your paper uses clinical and bioimpedance data collected from the **Internal Medicine Outpatient Clinic of Ankara VM Medical Park Hospital**:
- **Rows (Samples):** 329 patients
- **Target (`Gallstone Status`):** `1` = Gallstone Disease (161 patients, 49.5%), `0` = Non-Gallstone (168 patients, 50.5%)
- **Columns (Features):** 38 features spanning 3 medical domains:
  1. **Demographic:** Age, Gender, Height, Weight, BMI
  2. **Bioimpedance (Body Composition):** Total Body Water (TBW), Extracellular Water (ECW), Intracellular Water (ICW), ECF/TBW, Visceral Fat Area (VFA), Visceral Muscle Area (VMA), Bone Mass, Lean Mass
  3. **Laboratory / Biochemical:** C-Reactive Protein (CRP), Vitamin D, Alkaline Phosphatase (ALP), AST, ALT, Glucose, Cholesterol, LDL, HDL, Triglyceride, Creatinine, Hemoglobin (HGB)

---

## 2. The Golden Rule: Prevent Data Leakage

### Software Engineering Analogy
Imagine writing unit tests where your code peeks at the test inputs to hardcode answers—your CI passes 100%, then crashes in production!

In ML, **Data Leakage** happens when information from the **Test Set** leaks into the **Training Pipeline**:
- **WRONG (Leaks test data):**
  ```python
  X_scaled = StandardScaler().fit_transform(X)  # uses mean/std of ALL data including test!
  X_train, X_test = train_test_split(X_scaled, y)
  ```
- **RIGHT (Leakage-Free — exactly how `src/models.py` does it):**
  ```python
  X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)  # learn mean & std ONLY from X_train
  X_test_scaled  = scaler.transform(X_test)       # apply X_train's mean & std to X_test
  ```
Notice `fit_transform` on `X_train`, and **`transform` only** on `X_test`.

---

## 3. Step-by-Step Preprocessing in Your Paper & Code

### Step A: IQR Outlier Capping (Winsorization)
Extreme lab values (e.g., an acutely inflamed patient's CRP spike) can distort linear and distance-based models.
Instead of deleting precious patients (you only have 329!), your code **caps** extreme values using the **Interquartile Range (IQR)**:
- $Q_1$ = 25th percentile, $Q_3$ = 75th percentile
- $\text{IQR} = Q_3 - Q_1$
- $\text{Lower Bound} = Q_1 - 1.5 \times \text{IQR}$, $\quad \text{Upper Bound} = Q_3 + 1.5 \times \text{IQR}$
- Any value below Lower Bound is clipped to Lower Bound; any value above Upper Bound is clipped to Upper Bound (`df[col].clip(lower, upper)`).

*Real-life analogy:* Like clamping a noisy sensor reading to `[min_valid, max_valid]` instead of dropping the entire API request.

### Step B: Correlation-Based Feature Filtering (`|r| > 0.90`)
Bioimpedance devices output tightly linked measurements (e.g., Weight, BMI, Fat Mass, Lean Mass, TBW). When two features have Pearson correlation $|r| > 0.90$, they carry nearly duplicate information.
- Your pipeline computes the correlation matrix on `X_train_capped` and drops one feature from any pair with $|r| > 0.90$.
- **Why it helps:** Reduces noise, lowers overfitting risk, speeds up training, and makes SHAP/LIME feature attribution cleaner.

### Step C: Feature Standardization (`StandardScaler`)
Transforms every feature to **mean = 0** and **standard deviation = 1**:
$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
- **Critical for:** Logistic Regression, SGD, SVM, KNN (which rely on dot products or Euclidean distances).
- **Optional for:** Decision Trees / Random Forest / XGBoost (tree splits are scale-invariant, though keeping a uniform pipeline is clean practice).

### Step D: Embedded Feature Selection (L1 Regularization in `src/models.py`)
In `src/models.py`, an additional step uses `SelectFromModel(LogisticRegression(penalty='l1', C=0.1))`:
- **L1 (Lasso) penalty** shrinks the weights of weak features to **exact zero**, automatically keeping only the strongest linear predictors (8 features in `src/models.py`).
- *Note:* We will see in Module 07 how keeping all preprocessed features vs. shrinking to 8 features changes which model wins!

---

## 4. Proof That Preprocessing Worked (From Your Paper's Table II)

| Model | Raw Data Baseline | After Preprocessing | Lift |
|---|---:|---:|---:|
| **XGBoost (XGB)** | 85.93% | **87.50%** | +1.57 pp |
| **Logistic Regression (LR)** | 79.68% | **85.93%** | +6.25 pp |
| **SGD Classifier** | 67.18% | **82.81%** | +15.63 pp |

Look at SGD (+15.63 percentage points!) and Logistic Regression (+6.25 pp): linear/gradient models jumped massively once outliers were capped and features were standardized!

---

## Hands-On Practice
Run the EDA script right now to see real numbers from `data/gallstone.csv`:
```bash
./venv/bin/python learn/practice/01_explore_gallstone_data.py
```

**Next:** Open [03_ml_algorithms_deep_dive.md](03_ml_algorithms_deep_dive.md) to master all 10 algorithms!
