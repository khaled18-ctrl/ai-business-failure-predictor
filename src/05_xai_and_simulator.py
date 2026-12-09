import sys
import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.inspection import permutation_importance
from config import BASE_DIR, PROCESSED_DATA_PATH, MODELS_DIR, FIGURES_DIR, RANDOM_STATE, signed_log_array

# إتاحة الدالة لـ pickle عند تحميل النماذج المحفوظة مسبقاً
sys.modules["__main__"].signed_log_array = signed_log_array

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("talk", font_scale=0.84)
REPORTS_DIR = BASE_DIR / "reports"


def simulate_recovery(row_df: pd.DataFrame, pipe, feature_cols: list,
                      liquidity_boost_pct: float = 25.0,
                      debt_reduction_pct: float = 20.0,
                      profit_boost_pct: float = 20.0) -> dict:
    base_X = row_df[feature_cols].copy()
    sim_X = base_X.copy()

    if "X1" in sim_X.columns:
        sim_X["X1"] = sim_X["X1"] * (1.0 + liquidity_boost_pct / 100.0)
    if "X6" in sim_X.columns:
        sim_X["X6"] = sim_X["X6"] * (1.0 + profit_boost_pct / 100.0)
    if "X11" in sim_X.columns:
        sim_X["X11"] = sim_X["X11"] * (1.0 + profit_boost_pct / 100.0)
    if "X14" in sim_X.columns:
        sim_X["X14"] = sim_X["X14"] * (1.0 - debt_reduction_pct / 100.0)
    if "X18" in sim_X.columns:
        sim_X["X18"] = sim_X["X18"] * (1.0 - debt_reduction_pct / 100.0)

    eps = 1e-3
    if {"X6", "X11", "X14", "X10", "net_balance_ratio"}.issubset(sim_X.columns):
        sim_X["net_balance_ratio"] = (sim_X["X6"] + sim_X["X11"]) / (
            sim_X["X14"].abs() + sim_X["X10"].abs() + eps
        )
    if {"X1", "X4", "X14", "liquidity_buffer"}.issubset(sim_X.columns):
        sim_X["liquidity_buffer"] = (sim_X["X1"] - sim_X["X4"]) / (sim_X["X14"].abs() + eps)
    if {"X14", "X18", "X10", "X3", "debt_pressure_ratio"}.issubset(sim_X.columns):
        sim_X["debt_pressure_ratio"] = (sim_X["X14"] + sim_X["X18"]) / (
            sim_X["X10"].abs() + sim_X["X3"].abs() + eps
        )
    if {"X6", "X2", "X9", "profit_to_revenue_proxy"}.issubset(sim_X.columns):
        sim_X["profit_to_revenue_proxy"] = sim_X["X6"] / (
            sim_X["X2"].abs() + sim_X["X9"].abs() + eps
        )

    p_before = float(pipe.predict_proba(base_X)[:, 1][0])
    p_after = float(pipe.predict_proba(sim_X)[:, 1][0])
    risk_drop = p_before - p_after

    return {
        "prob_before": p_before,
        "prob_after": p_after,
        "risk_reduction": risk_drop,
        "relative_reduction_pct": (risk_drop / max(p_before, 1e-6)) * 100.0,
    }


def run_xai_and_sim(df: pd.DataFrame):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(MODELS_DIR / "best_failure_model.joblib")
    best_model_name = bundle["best_model_name"]
    best_pipe = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]

    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(df), size=min(6000, len(df)), replace=False)
    X_sample = df.iloc[sample_idx][feature_cols]
    y_sample = df.iloc[sample_idx]["target"].values

    perm = permutation_importance(
        best_pipe, X_sample, y_sample,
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
    plt.title(f"Top 15 Bankruptcy Risk Drivers (Permutation PR-AUC Importance — {best_model_name})", fontweight="bold")
    plt.xlabel("Mean PR-AUC Drop When Permuted")
    plt.ylabel("Financial / Engineered Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "06_xai_top_drivers.png", dpi=300)
    plt.close()

    probs_all = best_pipe.predict_proba(df[feature_cols])[:, 1]
    df_scored = df.copy()
    df_scored["pred_prob"] = probs_all

    high_risk_candidates = df_scored[df_scored["pred_prob"].between(0.45, 0.90)]
    if len(high_risk_candidates) == 0:
        high_risk_candidates = df_scored.sort_values("pred_prob", ascending=False)

    sample_row = high_risk_candidates.iloc[[0]]
    sim_res = simulate_recovery(
        sample_row, best_pipe, feature_cols,
        liquidity_boost_pct=25.0, debt_reduction_pct=20.0, profit_boost_pct=20.0
    )

    plt.figure(figsize=(8.5, 5.5))
    stages = ["Before Recovery\n(Current State)", "After Recovery\n(Simulated Plan)"]
    values = [sim_res["prob_before"] * 100, sim_res["prob_after"] * 100]
    colors = ["#dc2626", "#16a34a"]
    bars = plt.bar(stages, values, color=colors, width=0.45)
    plt.ylim(0, max(values + [10]) * 1.2)
    plt.ylabel("Predicted Failure Probability (%)")
    plt.title(f"Recovery Simulator Demo — Company: {sample_row['company_name'].values[0]} (FY {int(sample_row['fyear'].values[0])})", fontweight="bold")
    for bar, val in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "07_recovery_simulator_demo.png", dpi=300)
    plt.close()

    report_lines = [
        "=== EXPLAINABLE AI & RECOVERY SIMULATOR REPORT ===",
        f"Model Evaluated: {best_model_name}",
        f"Sample Company: {sample_row['company_name'].values[0]} | Fiscal Year: {int(sample_row['fyear'].values[0])} | Division: {sample_row['Division'].values[0]}",
        f"Failure Probability Before Simulation: {sim_res['prob_before']*100:.2f}%",
        f"Failure Probability After Simulation : {sim_res['prob_after']*100:.2f}%",
        f"Absolute Risk Reduction           : {sim_res['risk_reduction']*100:.2f} percentage points",
        f"Relative Risk Reduction (%)       : {sim_res['relative_reduction_pct']:.2f}%",
        "",
        "--- Top 10 Risk Drivers ---",
        imp_df.head(10).to_string(index=False),
        "",
        "--- Generated Figures ---",
        "1. reports/figures/06_xai_top_drivers.png",
        "2. reports/figures/07_recovery_simulator_demo.png",
    ]
    (REPORTS_DIR / "recovery_simulation_report.txt").write_text("\n".join(report_lines), encoding="utf-8")
    print("XAI & Recovery Simulator reports and figures saved in:", REPORTS_DIR)


if __name__ == "__main__":
    df_in = pd.read_csv(PROCESSED_DATA_PATH)
    run_xai_and_sim(df_in)
