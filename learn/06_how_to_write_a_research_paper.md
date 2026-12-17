# Module 06: How to Write a Strong ML Research Paper (ACM / IEEE Guide)

Writing a research paper is very different from writing documentation or a blog post. Think of a research paper as a **structured legal argument backed by reproducible experiments**.

---

## 1. The Standard Structure (IMRaD for ML Conferences)

Every ACM (`acmart`) and IEEE (`IEEEtran`) ML paper follows a clear story arc:

| Section | Core Job | What Makes It Strong |
|---|---|---|
| **Title** | State *Method + Problem + Domain* clearly | Specific, concise, searchable (*"Explainable AI for Early Gallstone Prediction: A Transparent XGBoost Approach using Clinical and Bioimpedance Data"*). |
| **Abstract** | 150–250 word standalone summary | 4 beats: **Problem** $\rightarrow$ **Proposed Method** $\rightarrow$ **Exact Numbers** (89.06% Acc, 90.63% Rec, 89.23% F1) $\rightarrow$ **Clinical Impact**. |
| **I. Introduction** | Convince the reader *why this problem matters* | **Motivation** (10–15% prevalence) $\rightarrow$ **Problem/Gap** (black-box AI lacks trust) $\rightarrow$ **Explicit Numbered Objectives** $\rightarrow$ **Significance**. |
| **II. Literature Review** | Show what others did & **what is still missing** | Don't just list papers—**synthesize the gap**: *"Prior works hit 80–87.5%, and most omit XAI."* |
| **III. Materials & Methods** | Let another engineer reproduce your work | Dataset source & class balance, exact preprocessing steps (IQR, corr > 0.90, StandardScaler), 80/20 split, models tested, tuning grid, CV setup, metric formulas, XAI tools. |
| **IV. Results & Discussion** | Prove your method works with evidence | **3 essential tables/proofs:** (1) Full model benchmark, (2) Stage/ablation progression (`Baseline -> Preproc -> Tuned`), (3) Comparison with recent SOTA studies + XAI plots. |
| **V. Conclusions & Future Work** | Summarize contribution honestly | Restate key finding, **explicitly acknowledge limitations** (single-center 329 samples), and give concrete next steps (multi-center validation, real-time trials). |

---

## 2. The 6 Things Peer Reviewers Immediately Check

When an ACM/IEEE reviewer opens your PDF, they look for these red flags and green flags:

1. **Clear Contribution:** What is new? *(Here: Combining leakage-safe preprocessing + GridSearch-tuned XGBoost + dual SHAP & LIME on clinical/bioimpedance data to reach 89.06%.)*
2. **Data Leakage Check:** Did preprocessing happen *after* train/test split? (Always state this clearly!)
3. **Fair Baselines:** Did you test multiple model families (not just your favorite model)? *(Your Table I tests 10 classifiers!)*
4. **Ablation / Stage Proof:** Did preprocessing and tuning actually help? *(Your Table II proves `85.93% -> 87.50% -> 89.06%`!)*
5. **Right Metric for the Domain:** In healthcare, reporting **only Accuracy** gets criticized. Reporting **Accuracy, Precision, Recall (90.63%), and F1-Score** shows domain maturity.
6. **Honest Limitations & Clean Citations:** Never overclaim ("our model solves gallstone disease forever"). Mention single-center cohort size and ethical/privacy requirements, and keep references focused, accurate, and directly cited in text (your clean 16-reference list!).

---

## 3. Common Mistakes Beginners Make (And How You Avoided Them)

- **Mistake 1:** Dumping raw code or huge walls of unformatted numbers. $\rightarrow$ *Fix:* Clean `booktabs` tables + high-DPI plots.
- **Mistake 2:** Citing 35 loosely related papers. $\rightarrow$ *Fix:* Keep only essential, directly cited references (16 focused citations).
- **Mistake 3:** Copying phrasing from other papers (triggering iThenticate similarity). $\rightarrow$ *Fix:* Always write explanations and conclusions in your own technical voice.
- **Mistake 4:** Presenting accuracy without explaining *why* the model predicted what it predicted. $\rightarrow$ *Fix:* Dual XAI (SHAP + LIME).

**Next:** Open [07_gallstone_paper_complete_walkthrough.md](07_gallstone_paper_complete_walkthrough.md) to trace every single part of YOUR paper and codebase!
