# ICEFronT 2026 — A-to-Z Presenter Guide (Paper ID: 797)

**Title:** *Explainable AI for Early Gallstone Prediction: A Transparent XGBoost Approach using Clinical and Bioimpedance Data*  
**Deck:** `presentation/ICEFronT_2026_Gallstone_XAI.pptx` (12 slides, ICEFronT 2026 brand theme)  
**Time Budget:** **12 minutes total** — **10 minutes presentation** + **2 minutes Q&A**

---

## Slide-by-Slide Timing & Talking Points

| Slide | Title | Time | What to Highlight |
|---:|:---|---:|:---|
| **1** | Title Slide | 0:25 | Introduce yourself (Md. Nahid Amin, HSTU), Paper ID `797`, and the goal: *high-accuracy + explainable* gallstone prediction. |
| **2** | Presentation Outline | 0:20 | Briefly outline the 6 sections so the chair and audience know the flow. |
| **3** | Introduction & Clinical Motivation | 0:50 | Highlight the 3 stat cards (`10–15%` prevalence, `329` balanced cohort, `38` clinical/bioimpedance features) and why early non-invasive screening prevents costly surgery. |
| **4** | Problem Statement & Objectives | 0:55 | Contrast traditional BMI/age screening and black-box ML against our 4 numbered objectives (XGBoost pipeline, 10-model benchmark, SHAP + LIME, biomarker discovery). |
| **5** | Dataset & Proposed 6-Stage Methodology | 1:25 | Walk left-to-right across the **6-stage flow**: Cleaning (85.93%) → Leakage-free Preprocessing (IQR, Corr > 0.90, StandardScaler) → 80/20 Split → 10 Models (87.50%) → Grid Search (89.06%) → 5-Fold CV + SHAP & LIME. |
| **6** | 10-Model Classification Benchmark | 0:55 | Point to the horizontal bar chart and top-5 table: **XGBoost led all 10 models at 87.50%** across every metric, ahead of LR (85.94%) and SGD (82.81%). |
| **7** | Hyperparameter Tuning & Final Performance | 1:15 | Show Grid Search optimal values (`n_estimators=200`, `max_depth=3`, `learning_rate=0.2`, `subsample=0.8`), the **+3.13 pp** gain chart (`85.93% → 87.50% → 89.06%`), the 4 KPI cards, and why **90.63% Recall** minimizes missed gallstone patients. |
| **8** | Comparison with Recent Tabular Studies | 0:55 | Point to the SOTA bar chart + table: **our 89.06% outperforms 6 recent studies** (80.21%–87.50%) while integrating **both SHAP and LIME**. |
| **9** | Explainable AI: Global (SHAP) & Local (LIME) | 1:30 | **Left (SHAP):** **C-Reactive Protein (CRP)** is #1 globally, followed by Vitamin D & VFA. **Right (LIME):** Sample patient (P = 0.99 No Gallstone) explained transparently at the bedside. |
| **10** | Conclusions & Future Work | 1:00 | Recap 89.06% accuracy / 90.63% recall + clinical trust, then state future work: multi-center validation, broader XAI audits, and real-time clinical workflow trials. |
| **11** | References | 0:10 | Briefly note key clinical, XAI, and benchmark references. |
| **12** | Thank You & Q&A | 2:00 | Thank the audience and invite questions. |

---

## Top 5 Expected Q&A Questions & Crisp Answers

1. **Why is Recall (90.63%) more important than Precision here?**  
   *Answer:* In medical screening, a False Negative means missing a gallstone patient who may develop biliary obstruction or acute inflammation. High recall (90.63%) minimizes missed cases.
2. **Why did XGBoost beat other models on 329 samples?**  
   *Answer:* Regularized gradient-boosted trees with shallow depth (`max_depth=3`) and row subsampling (`0.8`) capture non-linear biomarker interactions without overfitting small tabular data.
3. **How did you prevent data leakage during preprocessing?**  
   *Answer:* After splitting 80/20, IQR capping bounds, correlation drop columns (`> 0.90`), and `StandardScaler` parameters were computed strictly on the training set and applied to the test set.
4. **Why use both SHAP and LIME?**  
   *Answer:* SHAP provides **global** cohort-wide biomarker ranking (CRP #1), while LIME provides **local** explanations for a single patient's bedside prediction.
5. **What is the main limitation of this study?**  
   *Answer:* The 329-patient cohort is from a single hospital (Ankara VM Medical Park). Multi-center external validation and real-time clinical workflow trials are our immediate next steps.
