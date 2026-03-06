import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
import shap
import lime
import lime.lime_tabular
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel

from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB

def load_data(filepath):
    """Loads the dataset."""
    df = pd.read_csv(filepath)
    X = df.drop("Gallstone Status", axis=1)
    y = df["Gallstone Status"]
    return X, y

def compute_iqr_bounds(df, features):
    """Computes IQR bounds for outlier capping."""
    iqr_bounds = {}
    for col in features:
        if col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            iqr_bounds[col] = (lower, upper)
    return iqr_bounds

def cap_with_bounds(df, bounds):
    """Caps outliers based on precomputed IQR bounds."""
    for feature, (lower, upper) in bounds.items():
        if feature in df.columns:
            df[feature] = df[feature].clip(lower=lower, upper=upper)
    return df

def preprocess_data(X_train, X_test, y_train):
    """Outlier capped, correlation-based feature selection, scaling, and L1 feature selection."""
    features = [
        "Age", "Height", "Weight", "Body Mass Index (BMI)",
        "Total Body Water (TBW)", "Extracellular Water (ECW)", "Intracellular Water (ICW)",
        "Total Body Fat Ratio (TBFR) (%)", "Lean Mass (LM) (%)", "Body Protein Content (Protein) (%)",
        "Visceral Fat Rating (VFR)", "Bone Mass (BM)", "Total Fat Content (TFC)",
        "Visceral Fat Area (VFA)", "Visceral Muscle Area (VMA) (Kg)", "Hepatic Fat Accumulation (HFA)",
        "Glucose", "Total Cholesterol (TC)", "Low Density Lipoprotein (LDL)", "High Density Lipoprotein (HDL)",
        "Triglyceride", "Aspartat Aminotransferaz (AST)", "Alanin Aminotransferaz (ALT)",
        "Alkaline Phosphatase (ALP)", "Creatinine", "Glomerular Filtration Rate (GFR)",
        "C-Reactive Protein (CRP)", "Hemoglobin (HGB)", "Vitamin D"
    ]
    
    # 1. Outlier capping
    iqr_bounds = compute_iqr_bounds(X_train, features)
    X_train_capped = cap_with_bounds(X_train.copy(), iqr_bounds)
    X_test_capped = cap_with_bounds(X_test.copy(), iqr_bounds)

    # 2. Filter Method (Correlation-based)
    corr_matrix = X_train_capped.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [col for col in upper.columns if any(upper[col] > 0.9)]
    
    X_train_filt = X_train_capped.drop(columns=to_drop)
    X_test_filt = X_test_capped.drop(columns=to_drop)
    
    # 3. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_filt)
    X_test_scaled = scaler.transform(X_test_filt)
    
    # 4. Embedded Method (L1 Feature Selection)
    l1_selector = SelectFromModel(
        LogisticRegression(penalty='l1', solver='liblinear', C=0.1, random_state=42)
    )
    X_train_emb = l1_selector.fit_transform(X_train_scaled, y_train)
    X_test_emb = l1_selector.transform(X_test_scaled)
    
    selected_features = X_train_filt.columns[l1_selector.get_support()].tolist()
    
    return X_train_emb, X_test_emb, selected_features

def get_models():
    return {
        "SVM": SVC(probability=True, random_state=42), # Added probability=True for SHAP/LIME compatibility if needed
        "DT": DecisionTreeClassifier(random_state=42),
        "RF": RandomForestClassifier(random_state=42),
        "SGD": SGDClassifier(loss='log_loss', random_state=42), # Using log_loss for probability
        "ABC": AdaBoostClassifier(random_state=42),
        "XGB": XGBClassifier(eval_metric='logloss', random_state=42),
        "LR": LogisticRegression(max_iter=1000, random_state=42),
        "NB": GaussianNB(),
        "GB": GradientBoostingClassifier(random_state=42),
        "KNN": KNeighborsClassifier()
    }

def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    results = []
    trained_models = {}
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision_weighted',
        'recall': 'recall_weighted',
        'f1': 'f1_weighted'
    }
    
    for name, model in models.items():
        print(f"Training and Evaluating {name}...")
        
        cv_results = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        pre = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1  = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        
        results.append([
            name,
            cv_results['test_accuracy'].mean(),
            cv_results['test_precision'].mean(),
            cv_results['test_recall'].mean(),
            cv_results['test_f1'].mean(),
            acc, pre, rec, f1
        ])
        trained_models[name] = model
        
    results_df = pd.DataFrame(results, columns=[
        "Model", "CV Accuracy", "CV Precision", "CV Recall", "CV F1",
        "Test Accuracy", "Test Precision", "Test Recall", "Test F1"
    ])
    
    return results_df, trained_models

def apply_shap(model, X_train, X_test, feature_names, model_name):
    print(f"Applying SHAP for {model_name}...")
    
    # Using TreeExplainer for tree-based models, otherwise KernelExplainer
    tree_models = (DecisionTreeClassifier, RandomForestClassifier, XGBClassifier, GradientBoostingClassifier)
    
    if isinstance(model, tree_models):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)
    else:
        # For non-tree models, use a background dataset (kmeans to speed up KernelExplainer)
        background = shap.kmeans(X_train, 10)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test)
        
    # Check shape of shap_values for binary classification vs multiclass output
    if isinstance(shap_values, list):
         shap_values = shap_values[1] # Choose positive class

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names, show=False)
    plt.title(f"SHAP Summary Plot ({model_name})")
    plt.tight_layout()
    plt.savefig(f"results/shap_summary_{model_name}.png", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved SHAP plot to results/shap_summary_{model_name}.png")


def apply_lime(model, X_train, X_test, y_train, feature_names, model_name):
    print(f"Applying LIME for {model_name}...")
    
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data=X_train,
        feature_names=feature_names,
        class_names=["No Gallstone (0)", "Gallstone (1)"],
        mode='classification',
        random_state=42
    )
    
    # Pick a sample from test set (e.g., the first instance)
    idx = 0
    exp = explainer.explain_instance(
        data_row=X_test[idx], 
        predict_fn=model.predict_proba,
        num_features=10
    )
    
    # Save the plot
    fig = exp.as_pyplot_figure()
    plt.title(f"LIME Explanation for Instance {idx} ({model_name})")
    plt.tight_layout()
    plt.savefig(f"results/lime_explanation_{model_name}_idx{idx}.png", bbox_inches='tight', dpi=300)
    plt.close()
    print(f"Saved LIME plot to results/lime_explanation_{model_name}_idx{idx}.png")


def main():
    path = 'data/gallstone.csv'
    X, y = load_data(path)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, stratify=y, random_state=42
    )
    
    print("Preprocessing data...")
    X_train_emb, X_test_emb, selected_features = preprocess_data(X_train, X_test, y_train)
    
    print(f"Selected features count: {len(selected_features)}")
    
    models = get_models()
    results_df, trained_models = train_and_evaluate(models, X_train_emb, y_train, X_test_emb, y_test)
    
    print("\n===== Final Model Performance =====")
    print(results_df.sort_values(by="Test F1", ascending=False))
    
    # Select the best model based on Test F1 Score
    best_model_name = results_df.sort_values(by="Test F1", ascending=False).iloc[0]["Model"]
    best_model = trained_models[best_model_name]
    
    print(f"\nBest Model selected for XAI: {best_model_name}")
    
    # Apply XAI (SHAP & LIME)
    apply_shap(best_model, X_train_emb, X_test_emb, selected_features, best_model_name)
    apply_lime(best_model, X_train_emb, X_test_emb, y_train, selected_features, best_model_name)
    
if __name__ == "__main__":
    main()
