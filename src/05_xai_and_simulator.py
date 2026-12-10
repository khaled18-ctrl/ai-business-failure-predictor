import sys
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance
from config import BASE_DIR, PROCESSED_DATA_PATH, MODELS_DIR, FIGURES_DIR, RANDOM_STATE, signed_log_array

# إتاحة الدالة لـ pickle عند تحميل النماذج المحفوظة مسبقاً
sys.modules["__main__"].signed_log_array = signed_log_array

plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({"font.size": 11})
REPORTS_DIR = BASE_DIR / "reports"


def shift_feature(sim_X: pd.DataFrame, col: str, pct: float) -> pd.DataFrame:
    if col not in sim_X.columns:
        return sim_X
    delta = (pct / 100.0) * sim_X[col].abs()
    sim_X[col] = sim_X[col] + delta
    diff_col = f"{col}_yoy_diff"
    pct_col = f"{col}_yoy_pct"
    if diff_col in sim_X.columns:
        prev = (sim_X[col] - delta) - sim_X[diff_col]
        sim_X[diff_col] = sim_X[col] - prev
        if pct_col in sim_X.columns:
            sim_X[pct_col] = ((sim_X[col] - prev) / (prev.abs() + 1.0)).clip(-5, 5)
    return sim_X


def recompute_derived_columns(sim_X: pd.DataFrame) -> pd.DataFrame:
    eps = 1e-3
    if {"X6", "X11", "X14", "X10", "ratio_1"}.issubset(sim_X.columns):
        sim_X["ratio_1"] = (sim_X["X6"] + sim_X["X11"]) / (
            sim_X["X14"].abs() + sim_X["X10"].abs() + eps
        )
    if {"X1", "X4", "X14", "ratio_2"}.issubset(sim_X.columns):
        sim_X["ratio_2"] = (sim_X["X1"] - sim_X["X4"]) / (sim_X["X14"].abs() + eps)
    if {"X14", "X18", "X10", "X3", "ratio_3"}.issubset(sim_X.columns):
        sim_X["ratio_3"] = (sim_X["X14"] + sim_X["X18"]) / (
            sim_X["X10"].abs() + sim_X["X3"].abs() + eps
        )
    if {"X6", "X2", "X9", "ratio_4"}.issubset(sim_X.columns):
        sim_X["ratio_4"] = sim_X["X6"] / (
            sim_X["X2"].abs() + sim_X["X9"].abs() + eps
        )
    if {"X7", "X5", "X2", "ratio_5"}.issubset(sim_X.columns):
        sim_X["ratio_5"] = (sim_X["X7"] - sim_X["X5"]) / (
            sim_X["X2"].abs() + eps
        )
    if "negative_metrics_count" in sim_X.columns:
        raw_x_cols = [c for c in [f"X{i}" for i in range(1, 17)] + ["X18"] if c in sim_X.columns]
        sim_X["negative_metrics_count"] = (sim_X[raw_x_cols] < 0).sum(axis=1)
    return sim_X


def simulate_sensitivity(row_df: pd.DataFrame, pipe, feature_cols: list,
                       x1_shift_pct: float = 25.0,
                       debt_shift_pct: float = -20.0,
                       profit_shift_pct: float = 20.0) -> dict:
    base_X = row_df[feature_cols].copy()
    sim_X = base_X.copy()

    sim_X = shift_feature(sim_X, "X1", x1_shift_pct)
    sim_X = shift_feature(sim_X, "X6", profit_shift_pct)
    sim_X = shift_feature(sim_X, "X11", profit_shift_pct)
    sim_X = shift_feature(sim_X, "X14", debt_shift_pct)
    sim_X = shift_feature(sim_X, "X18", debt_shift_pct)
    sim_X = recompute_derived_columns(sim_X)

    p_before = float(pipe.predict_proba(base_X)[:, 1][0])
    p_after = float(pipe.predict_proba(sim_X)[:, 1][0])
    score_delta = p_before - p_after

    return {
        "score_before": p_before,
        "score_after": p_after,
        "score_delta": score_delta,
        "relative_change_pct": (score_delta / max(p_before, 1e-6)) * 100.0,
    }


def run_xai_and_sim(df: pd.DataFrame):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODELS_DIR / "best_failure_model.joblib")
    best_model_name = bundle["best_model_name"]
    best_pipe = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]

    # استخدام نفس تقسيم المجموعات المستقل لحساب Permutation Importance على كامل Test Set
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    _, test_idx = next(gss.split(df, df["target"].values, groups=df["company_name"].values))
    test_df = df.iloc[test_idx]

    X_eval = test_df[feature_cols]
    y_eval = test_df["target"].astype(int).values

    perm = permutation_importance(
        best_pipe, X_eval, y_eval,
        n_repeats=5, scoring="average_precision",
        random_state=RANDOM_STATE, n_jobs=-1
    )

    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance_Mean": perm.importances_mean,
        "Importance_Std": perm.importances_std,
    }).sort_values("Importance_Mean", ascending=False).reset_index(drop=True)

    imp_df.to_csv(REPORTS_DIR / "top_risk_drivers.csv", index=False)

    top15 = imp_df.head(15).iloc[::-1]
    plt.figure(figsize=(11, 7))
    plt.barh(top15["Feature"], top15["Importance_Mean"], xerr=top15["Importance_Std"], color="#1d4ed8", alpha=0.9)
    plt.title(f"Top 15 Risk Drivers (Full Held-Out Test PR-AUC — {best_model_name})", fontweight="bold")
    plt.xlabel("Mean PR-AUC Drop When Permuted")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_xai_top_drivers.png", dpi=300)
    plt.close()

    probs_test = best_pipe.predict_proba(X_eval)[:, 1]
    test_scored = test_df.copy()
    test_scored["risk_score"] = probs_test

    # مثال توضيحي مختار من شريحة احتمالية محددة (0.45 - 0.90) وليس حالة عامة
    selection_note = "Selected from test records with model score in [0.45, 0.90] (illustrative example, not a general claim)."
    candidates = test_scored[test_scored["risk_score"].between(0.45, 0.90)]
    if len(candidates) == 0:
        candidates = test_scored.sort_values("risk_score", ascending=False)
        selection_note = "No test record in [0.45, 0.90]; selected highest-scoring test record (illustrative example, not a general claim)."

    sample_row = candidates.iloc[[0]]
    sim_res = simulate_sensitivity(
        sample_row, best_pipe, feature_cols,
        x1_shift_pct=25.0, debt_shift_pct=-20.0, profit_shift_pct=20.0
    )

    plt.figure(figsize=(8.5, 5.5))
    stages = ["Baseline\n(Current)", "Sensitivity Test\n(Shifted)"]
    values = [sim_res["score_before"] * 100, sim_res["score_after"] * 100]
    colors = ["#dc2626", "#16a34a"]
    bars = plt.bar(stages, values, color=colors, width=0.45)
    plt.ylim(0, max(values + [10]) * 1.2)
    plt.ylabel("Model Risk Score (%)")
    plt.title(f"Illustrative Sensitivity Demo — {sample_row['company_name'].values[0]} (FY {int(sample_row['fyear'].values[0])})", fontweight="bold")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_recovery_simulator_demo.png", dpi=300)
    plt.close()

    report_lines = [
        "=== EXPLAINABLE AI & SENSITIVITY SIMULATOR REPORT ===",
        f"Model Evaluated: {best_model_name} (Evaluated on Full Held-Out Test Split: {len(test_df):,} records)",
        f"Sample Selection Note: {selection_note}",
        f"Sample Company: {sample_row['company_name'].values[0]} | Fiscal Year: {int(sample_row['fyear'].values[0])} | Division: {sample_row['Division'].values[0]}",
        f"Model Risk Score Before Shift: {sim_res['score_before']*100:.2f}%",
        f"Model Risk Score After Shift : {sim_res['score_after']*100:.2f}%",
        f"Score Change (pts)           : {sim_res['score_delta']*100:.2f} percentage points",
        f"Relative Score Change (%)    : {sim_res['relative_change_pct']:.2f}%",
        "",
        "--- Top 10 Features by Permutation Importance (Full Test Set) ---",
        imp_df.head(10).to_string(index=False),
        "",
        "--- Generated Figures ---",
        "1. reports/figures/06_xai_top_drivers.png",
        "2. reports/figures/07_recovery_simulator_demo.png",
    ]
    (REPORTS_DIR / "recovery_simulation_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print("XAI & Sensitivity Simulator reports and figures saved in:", REPORTS_DIR)


if __name__ == "__main__":
    df_in = pd.read_csv(PROCESSED_DATA_PATH)
    run_xai_and_sim(df_in)