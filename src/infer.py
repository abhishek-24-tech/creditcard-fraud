import os
import json
import joblib
import pandas as pd
import numpy as np

MODELS_DIR = "models"

def load_model():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.joblib"))
    with open(os.path.join(MODELS_DIR, "metadata.json")) as f:
        meta = json.load(f)
    return model, meta

def main(input_csv, output_csv="scored.csv"):
    model, meta = load_model()
    feats = meta["features"]
    thr = meta["threshold"]

    df = pd.read_csv(input_csv)
    # If extra cols exist, align to training features:
    X = df[feats].copy()
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= thr).astype(int)

    out = df.copy()
    out["fraud_prob"] = probs
    out["fraud_pred"] = preds
    out.to_csv(output_csv, index=False)
    print(f"✅ Scored saved to {output_csv}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="CSV with same feature columns as training")
    ap.add_argument("--output", default="scored.csv")
    args = ap.parse_args()
    main(args.input, args.output)
