# Module 03: Deep Dive into All 10 ML Algorithms (With Real-Life Analogies & Code)

In your paper, you benchmarked **10 different machine learning classifiers**. Why 10? Because in ML there is **No Free Lunch**—no single algorithm wins on every dataset. Benchmarking across diverse families (linear, distance, probabilistic, kernel, tree, ensemble) proves your winning model truly earned #1.

---

## Family 1: Linear & Gradient-Based Classifiers

### 1. Logistic Regression (LR) — *Paper Accuracy: 85.94% (#2)*
- **Real-Life Analogy:** A weighted medical risk scorecard. Each biomarker gets a weight ($w_1 \cdot \text{CRP} + w_2 \cdot \text{VitD} + \dots + b$). A **sigmoid function** squashes that score into a probability between `0` and `1`:
  $$P(y=1 \mid x) = \sigma(w^T x + b) = \frac{1}{1 + e^{-(w^T x + b)}}$$
- **From-Scratch Python Intuition:**
  ```python
  import numpy as np
  def predict_proba(X, w, b):
      z = X @ w + b
      return 1.0 / (1.0 + np.exp(-z))
  ```
- **Pros:** Fast, interpretable, strong baseline once scaled.
- **Cons:** Assumes a **linear** decision boundary—cannot naturally capture complex interactions like *"high CRP matters twice as much when Vitamin D is low"*.

### 2. Stochastic Gradient Descent Classifier (SGD) — *Paper Accuracy: 82.81% (#3)*
- **Real-Life Analogy:** Finding the bottom of a foggy valley by checking the slope under your feet using **one random sample at a time** (instead of surveying the entire mountain first).
- **From-Scratch Update Step:**
  ```python
  # For one training sample (x_i, y_i):
  error = predict_proba(x_i, w, b) - y_i
  w = w - learning_rate * (error * x_i)
  b = b - learning_rate * error
  ```
- **Pros:** Scales to millions of rows. **Cons:** Sensitive to feature scaling and learning rate (which is why preprocessing boosted SGD from `67.18%` $\rightarrow$ `82.81%`!).

---

## Family 2: Distance, Probabilistic & Margin Classifiers

### 3. K-Nearest Neighbors (KNN) — *Paper Accuracy: 73.44% (#9)*
- **Real-Life Analogy:** *"Show me the $K=5$ past patients whose lab reports look most similar to this new patient; take a majority vote."*
- **Pros:** Zero training time; simple.
- **Cons:** Suffers from the **curse of dimensionality**—with 38 features, irrelevant columns add distance noise and dilute the true signal.

### 4. Gaussian Naïve Bayes (NB) — *Paper Accuracy: 75.00% (#8)*
- **Real-Life Analogy:** Uses Bayes' theorem to multiply the probability of each symptom independently.
- **Why "Naïve"?** It assumes every feature is **conditionally independent** (e.g., assumes Weight, BMI, and Visceral Fat have zero relationship!). That assumption is violated in medical bioimpedance data, capping its accuracy.

### 5. Support Vector Machine (SVM) — *Paper Accuracy: 79.69% (#4)*
- **Real-Life Analogy:** Drawing the **widest possible street** separating Gallstone and Non-Gallstone patients. Only the edge patients touching the curb (**support vectors**) define the boundary. With the **RBF kernel**, SVM projects data into higher dimensions to draw curved boundaries.
- **Pros:** Strong in high-dimensional spaces. **Cons:** Harder to interpret directly; needs scaling and careful `C`/`gamma` tuning.

---

## Family 3: Decision Trees & Ensemble Methods

### 6. Decision Tree (DT) — *Paper Accuracy: 62.50% (#10)*
- **Real-Life Analogy:** A medical flowchart of `if/else` questions (*"Is CRP > 4.2? Yes $\rightarrow$ check Vitamin D..."*).
- **How It Picks Splits (Gini Impurity):** At every node, it tests splits to make child groups as "pure" (mostly 1s or mostly 0s) as possible:
  $$\text{Gini} = 1 - (p_0^2 + p_1^2)$$
  ```python
  def gini(y):
      p1 = np.mean(y == 1)
      p0 = 1.0 - p1
      return 1.0 - (p0**2 + p1**2)
  ```
- **Why DT Ranked Last (62.50%):** A single unrestricted tree **memorizes** the 263 training patients (high variance / overfitting) and fails on unseen test patients!

### 7. Random Forest (RF — Bagging) — *Paper Accuracy: 79.69% (#6)*
- **Real-Life Analogy:** Instead of trusting one doctor's flowchart, ask **100 independent doctors** (each trained on a random subset of patients & features) and take the majority vote.
- **Why It Beats a Single Tree:** Averaging many noisy trees dramatically reduces variance (`62.50%` $\rightarrow$ `79.69%`).

### 8. AdaBoost Classifier (ABC) — *Paper Accuracy: 79.69% (#5)*
- **Real-Life Analogy:** A student studying for an exam who focuses extra study time on the **exact questions they got wrong** on the last practice test. Each weak tree puts higher weight on previously misclassified patients.

### 9. Gradient Boosting (GB) — *Paper Accuracy: 76.56% (#7)*
- **Real-Life Analogy:** Golf! Your first shot gets you close to the hole; your second shot corrects the **remaining error (residual)** of the first shot; your third shot corrects the remaining error of the second shot.
- Each new tree predicts the **gradient of the loss (residuals)** left behind by the sum of previous trees.

---

## Champion Deep Dive: 10. XGBoost (eXtreme Gradient Boosting) — *89.06% (#1)*

**XGBoost** (Chen & Guestrin, 2016) takes Gradient Boosting and engineers it to perfection for tabular data:

1. **Sequential Error Correction:** Builds `n_estimators=200` shallow trees one after another, each correcting previous mistakes:
   $$\hat{y}_i = \sum_{k=1}^{200} \eta \cdot f_k(x_i)$$
2. **Built-In Regularization (L1 + L2 on Leaf Weights):** Unlike vanilla Gradient Boosting, XGBoost adds a mathematical penalty for overly complex trees directly into its objective function:
   $$\mathcal{L} = \sum_{i} l(y_i, \hat{y}_i) + \sum_{k} \left(\gamma T_k + \frac{1}{2}\lambda \|w_k\|^2\right)$$
   This stops it from memorizing your 329-patient dataset!
3. **Why Your Exact Tuned Hyperparameters Worked So Well (Paper Table III):**
   - `max_depth = 3`: Shallow trees capture 2-way and 3-way biomarker interactions (e.g., CRP + Vitamin D + VFA) without memorizing individual patients.
   - `learning_rate = 0.2`: Scales each tree's step size so the ensemble converges smoothly.
   - `n_estimators = 200`: Enough sequential corrections to reach peak accuracy.
   - `subsample = 0.8`: Each tree only sees 80% of training rows—injecting randomness that prevents overfitting (like Random Forest + Boosting combined!).
   - `colsample_bytree = 1.0`: Considers all preprocessed features at each tree.

---

## Summary Cheat Sheet (All 10 Models)

| Model | Family | Needs Scaling? | Captures Non-Linearity? | Paper Acc. |
|---|---|---:|---:|---:|
| **XGB** | Regularized Boosting | No | Yes (Best) | **89.06% (Tuned)** |
| **LR** | Linear | **Yes** | No | 85.94% |
| **SGD** | Linear / Online | **Yes** | No | 82.81% |
| **SVM** | Kernel Margin | **Yes** | Yes | 79.69% |
| **ABC** | Adaptive Boosting | No | Yes | 79.69% |
| **RF** | Bagging Ensemble | No | Yes | 79.69% |
| **GB** | Gradient Boosting | No | Yes | 76.56% |
| **NB** | Probabilistic | No | Limited | 75.00% |
| **KNN** | Distance | **Yes** | Yes | 73.44% |
| **DT** | Single Tree | No | Yes (Overfits) | 62.50% |

**Next:** Open [04_evaluation_tuning_and_cv.md](04_evaluation_tuning_and_cv.md) to master Bias–Variance, Confusion Matrices, Cross-Validation, and Grid Search!
