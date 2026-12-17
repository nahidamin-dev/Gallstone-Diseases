# Module 08: Study Roadmap, Self-Check Quizzes & Best Free Resources

Knowledge sticks when you **test yourself** and **modify real code**. Use this module to lock in everything you learned and keep growing as an ML engineer and researcher.

---

## 1. Self-Check Quiz (Test Your Understanding)

Try answering all 6 questions before peeking at the answers below!

1. Why must `StandardScaler().fit_transform()` run **only** on `X_train` and never on the full dataset before splitting?
2. Why did `DecisionTreeClassifier` score only `62.50%` while `XGBoost` scored `89.06%` on the exact same dataset?
3. What do `max_depth=3` and `subsample=0.8` do inside XGBoost?
4. In gallstone screening, why is **Recall (90.63%)** clinically more critical than Precision (87.88%)?
5. What is the difference between **SHAP** and **LIME**?
6. Why did `src/models.py` (with L1 `C=0.1` selecting 8 features) behave differently from the paper's tuned XGBoost pipeline?

<details>
<summary><strong>Click to reveal answers</strong></summary>

1. Fitting on the full dataset leaks test-set mean and standard deviation into training (**Data Leakage**), artificially inflating test metrics.
2. A single unrestricted Decision Tree memorizes training noise (**high variance / overfitting**). XGBoost combines 200 shallow, regularized trees sequentially with subsampling, capturing non-linear patterns while controlling variance.
3. `max_depth=3` limits each tree to at most 3 levels of splits (preventing memorization); `subsample=0.8` trains each tree on a random 80% row sample (reducing variance).
4. High Recall minimizes **False Negatives** (missed sick patients who could suffer acute biliary obstruction or inflammation).
5. **SHAP** uses game theory (Shapley values) for consistent global + local biomarker rankings; **LIME** perturbs a single patient's features to fit a local linear model explaining that specific prediction.
6. Aggressive L1 linear selection (`C=0.1`) drops features that have non-linear value for trees, and `src/models.py` uses default hyperparameters without `GridSearchCV`.

</details>

---

## 2. Three Hands-On Coding Challenges (Using Your `venv/`)

1. **Challenge 1 (See Overfitting Live):**
   Open `learn/practice/02_compare_algorithms_step_by_step.py`, change XGBoost's `max_depth` from `3` to `12`, re-run, and compare **Train Accuracy vs. Test Accuracy**. Notice the widening gap!
2. **Challenge 2 (Inspect 5 Different Patients with LIME):**
   Run `learn/practice/03_xgboost_shap_lime_playground.py --patient 0`, then `--patient 1`, `--patient 2`, `--patient 3`, `--patient 4`. Notice how CRP and Vitamin D behave differently for Gallstone vs. No-Gallstone patients!
3. **Challenge 3 (Correlation Threshold Experiment):**
   In `learn/practice/01_explore_gallstone_data.py`, inspect which exact bioimpedance columns exceed correlation `0.90` and ask: *"Physiologically, why are those two columns redundant?"*

---

## 3. Best Free Study Resources (Curated for Software Engineers)

### Visual Intuition (Start Here!)
- **StatQuest with Josh Starmer (YouTube):** Watch his playlists on *Gradient Boost*, *XGBoost*, *SHAP*, *Confusion Matrix & ROC/AUC*, and *Bias-Variance*. Best intuitive ML explanations on the internet.
- **3Blue1Brown (YouTube):** *Essence of Linear Algebra* and *Neural Networks*—crystal-clear visual math.

### Practical Courses & Books
- **Google Machine Learning Crash Course (Free):** Fast, engineering-focused fundamentals (`developers.google.com/machine-learning/crash-course`).
- **Andrew Ng — Machine Learning Specialization (Coursera, Free Audit):** Gold standard for supervised learning, regularization, and tree ensembles.
- **Interpretable Machine Learning by Christoph Molnar (Free Online Book):** The #1 practical reference on **SHAP**, **LIME**, and XAI (`christophm.github.io/interpretable-ml-book/`).
- **Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow (Aurélien Géron):** Best end-to-end engineering book for building real ML pipelines.

---

## 4. Recommended 4-Week Study Schedule

- **Week 1 (Foundations + Data):** Read Modules 01–02, run `01_explore_gallstone_data.py`, and watch StatQuest's *Cross-Validation* & *Bias-Variance*.
- **Week 2 (Algorithms + XGBoost):** Read Modules 03–04, run `02_compare_algorithms_step_by_step.py`, do Challenge 1, and watch StatQuest's *XGBoost Parts 1–4*.
- **Week 3 (XAI + Code Mastery):** Read Modules 05 & 07, run `03_xgboost_shap_lime_playground.py` across 5+ patients, and skim Christoph Molnar's SHAP & LIME chapters.
- **Week 4 (Research Writing + Defense):** Read Module 06 + `presentation/PRESENTER_GUIDE.md`, and practice your 10-minute ICEFronT 2026 talk + Q&A out loud!
