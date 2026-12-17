# Machine Learning, AI & Research Paper Mastery Guide

Welcome! This folder is a **step-by-step mentor curriculum** designed specifically for a **software engineer transitioning into Machine Learning, AI algorithms, and academic research**—anchored directly to your ICEFronT 2026 gallstone prediction paper (`paper/main.tex`) and codebase (`src/models.py`).

---

## How to Study This Curriculum

Read the modules **in order** (1 to 8) and run the matching Python practice script right after reading each section.

| Order | Module | What You Will Master | Companion Practice |
|---:|:---|:---|:---|
| **01** | [01_ai_ml_foundations.md](01_ai_ml_foundations.md) | Software engineering vs. ML, AI vs. ML vs. DL, learning paradigms, why data analysis comes first | — |
| **02** | [02_data_analysis_and_preprocessing.md](02_data_analysis_and_preprocessing.md) | EDA on `data/gallstone.csv`, data leakage, IQR outlier capping, correlation filtering, scaling, L1 selection | `practice/01_explore_gallstone_data.py` |
| **03** | [03_ml_algorithms_deep_dive.md](03_ml_algorithms_deep_dive.md) | All 10 paper algorithms (LR, SGD, KNN, NB, SVM, DT, RF, ABC, GB, **XGBoost**) + from-scratch Python intuitions | `practice/02_compare_algorithms_step_by_step.py` |
| **04** | [04_evaluation_tuning_and_cv.md](04_evaluation_tuning_and_cv.md) | Bias–variance tradeoff, overfitting, confusion matrix, Accuracy/Precision/Recall/F1, 5-fold CV, Grid Search | `practice/02_compare_algorithms_step_by_step.py` |
| **05** | [05_explainable_ai_shap_and_lime.md](05_explainable_ai_shap_and_lime.md) | Opening the black box: SHAP (game theory / global) vs. LIME (local surrogate) + reading your paper's plots | `practice/03_xgboost_shap_lime_playground.py` |
| **06** | [06_how_to_write_a_research_paper.md](06_how_to_write_a_research_paper.md) | How to structure & write an ACM/IEEE ML paper, what reviewers look for, ablation & SOTA tables | — |
| **07** | [07_gallstone_paper_complete_walkthrough.md](07_gallstone_paper_complete_walkthrough.md) | Line-by-line walkthrough of your paper (`paper/sections/*.tex`) vs. `src/models.py` + defense Q&A | All 3 practice scripts |
| **08** | [08_study_roadmap_and_resources.md](08_study_roadmap_and_resources.md) | Self-check quizzes, coding challenges, best free courses/books, and a 4-week study plan | Hands-on challenges |

---

## Running the Companion Practice Scripts

From the repository root, run any script using your existing virtual environment:

```bash
./venv/bin/python learn/practice/01_explore_gallstone_data.py
./venv/bin/python learn/practice/02_compare_algorithms_step_by_step.py
./venv/bin/python learn/practice/03_xgboost_shap_lime_playground.py --patient 0
```

> **Mentor Tip:** Don't rush through all 8 modules in one night. Read one module, run the matching script, change one parameter (for example, `max_depth=3` $\rightarrow$ `max_depth=10`), and observe what breaks or improves. That feedback loop is how software engineers build real ML intuition.
