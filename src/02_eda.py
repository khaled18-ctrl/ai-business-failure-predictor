import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from config import BASE_DIR, RAW_DATA_PATH, PROCESSED_DATA_PATH, FIGURES_DIR

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("talk", font_scale=0.85)
PALETTE = {"alive": "#2563eb", "failed": "#dc2626"}
REPORTS_DIR = BASE_DIR / "reports"


def repair_units(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    xs = [c for c in [f"X{i}" for i in range(1, 19)] if c in df.columns]
    if not xs:
        return df
    k = df[xs] * 1000
    fix = (df[xs].round(0) != df[xs]) & ((k - k.round(0)).abs() < 1e-4)
    df[xs] = df[xs].where(~fix, k.round(0))
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = repair_units(df)
    df = df.copy()
    df = df.sort_values(["company_name", "fyear"]).reset_index(drop=True)

    if "X17" in df.columns and (df["X14"] == df["X17"]).all():
        df.drop(columns=["X17"], inplace=True)

    # تعريف التعثر: 1 فقط في آخر سنتين مسجلتين للشركة المتعثرة، و0 لباقي السنوات
    rev_rank = df.groupby("company_name")["fyear"].rank(ascending=False, method="first")
    df["target"] = ((df["status_label"] == "failed") & (rev_rank <= 2)).astype(int)

    # متغيرات هندسية تجريبية بأسماء محايدة (لا تفترض دلالات محاسبية غير مؤكدة)
    eps = 1e-3
    df["ratio_1"] = (df["X6"] + df["X11"]) / (df["X14"].abs() + df["X10"].abs() + eps)
    df["ratio_2"] = (df["X1"] - df["X4"]) / (df["X14"].abs() + eps)
    df["ratio_3"] = (df["X14"] + df["X18"]) / (df["X10"].abs() + df["X3"].abs() + eps)
    df["ratio_4"] = df["X6"] / (df["X2"].abs() + df["X9"].abs() + eps)
    df["ratio_5"] = (df["X7"] - df["X5"]) / (df["X2"].abs() + eps)

    raw_x_cols = [c for c in [f"X{i}" for i in range(1, 17)] + ["X18"] if c in df.columns]
    df["negative_metrics_count"] = (df[raw_x_cols] < 0).sum(axis=1)

    df["years_observed"] = df.groupby("company_name").cumcount() + 1
    for col in ["X1", "X6", "X11", "X14"]:
        df[f"{col}_yoy_diff"] = df.groupby("company_name")[col].diff().fillna(0.0)
        prev = df.groupby("company_name")[col].shift(1)
        df[f"{col}_yoy_pct"] = ((df[col] - prev) / (prev.abs() + 1.0)).fillna(0.0).clip(-5, 5)

    df["Division_code"] = df["Division"].astype("category").cat.codes

    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    for c in ["ratio_1", "ratio_2", "ratio_3", "ratio_4", "ratio_5"]:
        if c in df.columns:
            df[c] = df[c].fillna(df[c].median())

    return df


def run_eda(df: pd.DataFrame):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    status_counts = df["status_label"].value_counts().to_dict()
    total_rows = len(df)
    total_cols = df.shape[1]
    fail_rate_overall = df["target"].mean() * 100
    inf_count = int(np.isinf(df.select_dtypes(include=[np.number])).sum().sum())
    nan_count = int(df.select_dtypes(include=[np.number]).isna().sum().sum())

    div_summary = (
        df.groupby("Division")["target"]
        .agg(
            records="count",
            failed_records="sum",
            fail_rate_pct=lambda s: round(s.mean() * 100, 2),
        )
        .sort_values("fail_rate_pct", ascending=False)
        .reset_index()
    )
    div_summary.to_csv(REPORTS_DIR / "division_failure_summary.csv", index=False)

    report_lines = [
        "=== EDA SUMMARY REPORT: BUSINESS FAILURE PREDICTOR ===",
        f"Total Records: {total_rows:,}",
        f"Total Columns (after unit repair & feature engineering): {total_cols}",
        f"Alive Records: {status_counts.get('alive', 0):,}",
        f"Failed Status Records: {status_counts.get('failed', 0):,}",
        f"Target=1 Records (Last 2 Years of Failed Companies): {int(df['target'].sum()):,}",
        f"Overall Target Failure Rate (%): {fail_rate_overall:.2f}%",
        f"Numeric NaN Count: {nan_count} | Inf Count: {inf_count}",
        "",
        "--- Top Divisions by Failure Rate (%) ---",
        div_summary.to_string(index=False),
        "",
        "--- Generated Figures ---",
        "1. reports/figures/01_eda_overview.png",
        "2. reports/figures/02_eda_distributions_and_corr.png",
    ]
    (REPORTS_DIR / "eda_summary_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    # --- لوحة 1: التعثر عبر السنوات والقطاعات ---
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    yr = df.groupby("fyear")["target"].agg(count="count", fail_rate=lambda s: s.mean() * 100).reset_index()
    ax1 = axes[0]
    ax1_r = ax1.twinx()
    ax1.bar(yr["fyear"], yr["count"], color="#cbd5e1", alpha=0.75, label="Records")
    ax1_r.plot(yr["fyear"], yr["fail_rate"], color="#dc2626", marker="o", linewidth=2.5, label="Failure Rate (%)")
    ax1.set_title("Records & Failure Rate Over Time (1999-2018)", fontweight="bold")
    ax1.set_xlabel("Fiscal Year")
    ax1.set_ylabel("Number of Records", color="#475569")
    ax1_r.set_ylabel("Failure Rate (%)", color="#dc2626")
    ax1.grid(False)

    div_plot = div_summary[div_summary["records"] >= 50].sort_values("fail_rate_pct", ascending=True)
    axes[1].barh(div_plot["Division"], div_plot["fail_rate_pct"], color="#2563eb")
    axes[1].set_title("Failure Rate (%) by Industry Division", fontweight="bold")
    axes[1].set_xlabel("Failure Rate (%)")
    axes[1].set_ylabel("Division")
    for idx, row in enumerate(div_plot.itertuples()):
        axes[1].text(row.fail_rate_pct + 0.3, idx, f"{row.fail_rate_pct:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "01_eda_overview.png", dpi=300)
    plt.close()

    # --- لوحة 2: التوزيعات والارتباط ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6))

    cols_box = ["ratio_1", "ratio_2", "ratio_3"]
    q = df[cols_box].quantile([0.02, 0.98])
    q_low, q_high = q.loc[0.02], q.loc[0.98]
    sub = df.copy()
    for c in cols_box:
        sub[c] = sub[c].clip(q_low[c], q_high[c])

    melted = sub.melt(id_vars="status_label", value_vars=cols_box, var_name="Ratio", value_name="Value")
    sns.boxplot(data=melted, x="Ratio", y="Value", hue="status_label", palette=PALETTE, ax=axes[0], showfliers=False)
    axes[0].set_title("Experimental Ratios: Alive vs Failed", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=12)

    corr_cols = [
        "target", "ratio_1", "ratio_2",
        "ratio_3", "ratio_4",
        "ratio_5", "negative_metrics_count"
    ]
    corr = df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=axes[1], cbar_kws={"shrink": 0.8})
    axes[1].set_title("Correlation Heatmap (Experimental Ratios)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "02_eda_distributions_and_corr.png", dpi=300)
    plt.close()

    print("EDA reports & figures saved in:", REPORTS_DIR)


if __name__ == "__main__":
    if RAW_DATA_PATH.exists():
        raw_df = pd.read_csv(RAW_DATA_PATH)
        processed_df = build_features(raw_df)
        processed_df.to_csv(PROCESSED_DATA_PATH, index=False)
    else:
        processed_df = pd.read_csv(PROCESSED_DATA_PATH)
    run_eda(processed_df)