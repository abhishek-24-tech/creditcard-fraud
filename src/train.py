import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

from utils import (plot_roc, plot_pr, choose_threshold, plot_confusion,
                   save_json, feature_importance_plot)

DATA_PATH = os.path.join("data", "creditcard.csv")
MODELS_DIR = "models"
REPORTS_DIR = "reports"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

def load_data(path):
    df = pd.read_csv(path)
    # Columns: Time, V1..V28, Amount, Class
    # Sort by Time to create time-aware split
    df = df.sort_values("Time").reset_index(drop=True)
    return df

def time_aware_split(df, test_size=0.2):
    n = len(df)
    split_idx = int((1 - test_size) * n)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df

def build_candidates():
    # Baseline Logistic Regression (balanced class weight)
    lr_bal = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=None))
    ])

    # SMOTE + Logistic Regression
    lr_smote = ImbPipeline([
        ("smote", SMOTE(k_neighbors=3)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000))
    ])

    # Random Forest with balanced class weight
    rf_bal = RandomForestClassifier(
        n_estimators=400, max_depth=None, n_jobs=-1, class_weight="balanced_subsample",
        random_state=42
    )

    return {
        "lr_balanced": lr_bal,
        "lr_smote": lr_smote,
        "rf_balanced": rf_bal
    }

def evaluate_models(models, X_tr, y_tr, X_te, y_te):
    results = {}
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        prob = model.predict_proba(X_te)[:, 1]
        roc = roc_auc_score(y_te, prob)
        ap = average_precision_score(y_te, prob)  # PR-AUC
        results[name] = {
            "roc_auc": float(roc),
            "pr_auc": float(ap),
            "probs": prob  # keep for thresholding
        }
    return results

def main():
    df = load_data(DATA_PATH)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # Feature names for plotting
    feature_names = X.columns.tolist()

    # Split
    train_df, test_df = time_aware_split(df, test_size=0.2)
    X_tr = train_df.drop(columns=["Class"])
    y_tr = train_df["Class"].astype(int)
    X_te = test_df.drop(columns=["Class"])
    y_te = test_df["Class"].astype(int)

    models = build_candidates()
    results = evaluate_models(models, X_tr, y_tr, X_te, y_te)

    # Pick best by PR-AUC (primary on imbalanced problems)
    best_name = max(results, key=lambda k: results[k]["pr_auc"])
    best_model = models[best_name]
    best_probs = results[best_name]["probs"]

    # Choose threshold (either F1-best or precision target)
    threshold = choose_threshold(y_te, best_probs, strategy="f1")
    y_pred = (best_probs >= threshold).astype(int)

    # Save artifacts
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.joblib"))
    metadata = {
        "best_model": best_name,
        "threshold": threshold,
        "features": feature_names
    }
    with open(os.path.join(MODELS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Reports
    from sklearn.metrics import classification_report
    report_txt = classification_report(y_te, y_pred, digits=4)
    with open(os.path.join(REPORTS_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Best model: {best_name}\n")
        f.write(f"Threshold: {threshold:.4f}\n\n")
        f.write(report_txt)

    metrics = {
        "best_model": best_name,
        "threshold": threshold,
        "roc_auc": results[best_name]["roc_auc"],
        "pr_auc": results[best_name]["pr_auc"]
    }
    save_json(os.path.join(REPORTS_DIR, "metrics.json"), metrics)

    # Plots
    plot_roc(y_te, best_probs, os.path.join(REPORTS_DIR, "roc_curve.png"))
    plot_pr(y_te, best_probs, os.path.join(REPORTS_DIR, "pr_curve.png"))
    plot_confusion(y_te, y_pred, os.path.join(REPORTS_DIR, "confusion_matrix.png"))

    # Feature importances (if available)
    try:
        if hasattr(best_model, "named_steps"):
            inner = best_model.named_steps.get("clf", best_model)
        else:
            inner = best_model
        feature_importance_plot(inner, feature_names, os.path.join(REPORTS_DIR, "feature_importance.png"))
    except Exception:
        pass

    print("✅ Training complete")
    print(f"Best model: {best_name}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Artifacts saved in '{MODELS_DIR}' and reports in '{REPORTS_DIR}'.")

if __name__ == "__main__":
    main()
