from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b_low, b_high in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= b_low) & (
            y_prob < b_high if b_high < 1.0 else y_prob <= b_high
        )
        if mask.any():
            bin_acc = ((y_prob[mask] >= 0.5).astype(int) == y_true[mask]).mean()
            bin_conf = np.maximum(y_prob[mask], 1.0 - y_prob[mask]).mean()
            ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_patient_metrics(df_preds: pd.DataFrame) -> dict:
    """
    Accepts patch-level predictions with columns: ['patient_id', 'y_true', 'y_prob'].
    """
    df = df_preds.copy()
    df["y_pred"] = (df["y_prob"] >= 0.5).astype(int)

    # 1. Image Recognition Rate (IRR)
    irr = float((df["y_pred"] == df["y_true"]).mean())

    # 2. Official BreaKHis Patient Recognition Rate (PRR)
    patient_scores = df.groupby("patient_id").apply(
        lambda g: (g["y_pred"] == g["y_true"]).mean(), include_groups=False
    )
    prr = float(patient_scores.mean())

    # 3. Patient-Level Aggregated Predictions
    pt_agg = df.groupby("patient_id").agg(
        y_true=("y_true", "first"),
        mean_prob=("y_prob", "mean"),
        maj_vote=("y_pred", lambda s: int(s.mean() >= 0.5)),
    )
    pt_pred_mean = (pt_agg["mean_prob"] >= 0.5).astype(int)

    patient_acc_mean = float(accuracy_score(pt_agg["y_true"], pt_pred_mean))
    patient_acc_maj = float(accuracy_score(pt_agg["y_true"], pt_agg["maj_vote"]))
    patient_f1 = float(
        f1_score(pt_agg["y_true"], pt_pred_mean, average="macro", zero_division=0)
    )
    patient_auc = (
        float(roc_auc_score(pt_agg["y_true"], pt_agg["mean_prob"]))
        if pt_agg["y_true"].nunique() > 1
        else float("nan")
    )
    ece = compute_ece(pt_agg["y_true"].values, pt_agg["mean_prob"].values, n_bins=15)

    return {
        "IRR": round(irr, 4),
        "PRR": round(prr, 4),
        "Patient_Acc_Mean": round(patient_acc_mean, 4),
        "Patient_Acc_Maj": round(patient_acc_maj, 4),
        "Patient_Macro_F1": round(patient_f1, 4),
        "Patient_AUC": round(patient_auc, 4),
        "ECE": round(ece, 4),
    }


def log_benchmark_row(
    row_dict: dict,
    csv_path: str = "results/patient_microscopy_benchmark.csv",
):
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame([row_dict])
    if path.exists():
        old_df = pd.read_csv(path)
        out_df = pd.concat([old_df, new_df], ignore_index=True)
    else:
        out_df = new_df
    out_df.to_csv(path, index=False)
    print(f"Logged benchmark row to {csv_path}")


if __name__ == "__main__":
    # 3-patient unit test: A (4/4), B (2/4), C (0/2) -> PRR = 0.5000, IRR = 0.6000
    toy = pd.DataFrame(
        {
            "patient_id": ["A"] * 4 + ["B"] * 4 + ["C"] * 2,
            "y_true": [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            "y_prob": [0.9, 0.8, 0.7, 0.9, 0.8, 0.7, 0.2, 0.1, 0.8, 0.9],
        }
    )
    res = compute_patient_metrics(toy)
    print("Toy Unit Test:", res)
    assert abs(res["PRR"] - 0.5000) < 1e-6, f"Expected PRR=0.5000, got {res['PRR']}"
    assert abs(res["IRR"] - 0.6000) < 1e-6, f"Expected IRR=0.6000, got {res['IRR']}"
    print("Unit test PASSED!")