import json
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, classification_report,
                             confusion_matrix)

def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)

def plot_roc(y_true, y_scores, path):
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    auc = roc_auc_score(y_true, y_scores)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.4f}")
    plt.plot([0,1],[0,1],"--", lw=1, color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def plot_pr(y_true, y_scores, path):
    precision, recall, _ = precision_recall_curve(y_true, y_scores)
    ap = average_precision_score(y_true, y_scores)
    plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def choose_threshold(y_true, y_scores, strategy="f1", target_precision=0.9):
    precision, recall, thresholds = precision_recall_curve(y_true, y_scores)
    thresholds = np.append(thresholds, 1.0)  # align lengths
    if strategy == "precision_at_k":
        # choose highest threshold achieving >= target_precision
        mask = precision >= target_precision
        if mask.any():
            idx = np.where(mask)[0][-1]
            return float(thresholds[idx])
        return 0.5
    # default F1
    f1 = (2 * precision * recall) / (precision + recall + 1e-12)
    idx = np.nanargmax(f1)
    return float(thresholds[idx])

def plot_confusion(y_true, y_pred, path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Not Fraud","Fraud"],
                yticklabels=["Not Fraud","Fraud"])
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()

def feature_importance_plot(model, feature_names, path, top_n=20):
    # works for models with feature_importances_ or coef_
    import numpy as np
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
        names = np.array(feature_names)
    elif hasattr(model, "coef_"):
        vals = np.abs(model.coef_).ravel()
        names = np.array(feature_names)
    else:
        return
    idx = np.argsort(vals)[-top_n:]
    plt.figure(figsize=(6,6))
    plt.barh(names[idx], vals[idx])
    plt.title("Top feature importances")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
