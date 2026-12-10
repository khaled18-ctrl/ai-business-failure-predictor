import sys
import time
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)

BASE_DIR = Path(__file__).resolve().parent.parent
SRC_DIR = BASE_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import PROCESSED_DATA_PATH, MODELS_DIR, FIGURES_DIR, RANDOM_STATE, signed_log_array

sys.modules["__main__"].signed_log_array = signed_log_array
REPORTS_DIR = BASE_DIR / "reports"

st.set_page_config(
    page_title="AI Business Failure Predictor & Sensitivity Simulator",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_data():
    return pd.read_csv(PROCESSED_DATA_PATH)


@st.cache_resource
def load_model_bundle():
    return joblib.load(MODELS_DIR / "best_failure_model.joblib")


@st.cache_resource
def load_kmeans_bundle():
    km_path = MODELS_DIR / "kmeans_bundle.joblib"
    if km_path.exists():
        return joblib.load(km_path)
    return None


@st.cache_data
def score_mid_risk_records(_df: pd.DataFrame, _pipe, feature_cols: list, top_n: int = 300) -> pd.DataFrame:
    scored = _df.copy()
    scored["risk_score"] = _pipe.predict_proba(scored[feature_cols])[:, 1]
    mid_band = scored[scored["risk_score"].between(0.45, 0.90)].sort_values("risk_score", ascending=False)
    if len(mid_band) > 0:
        return mid_band.head(top_n).reset_index(drop=True)
    return scored.sort_values("risk_score", ascending=False).head(top_n).reset_index(drop=True)


@st.cache_data
def get_company_test_split(_df: pd.DataFrame, feature_cols: list):
    X = _df[feature_cols].copy()
    y = _df["target"].astype(int).values
    groups = _df["company_name"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    _, test_idx = next(gss.split(X, y, groups=groups))
    return X.iloc[test_idx].copy(), y[test_idx]


def precision_at_top_k(y_true: np.ndarray, scores: np.ndarray, top_frac: float) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    k = max(1, int(np.ceil(n * top_frac)))
    top_idx = np.argsort(-scores)[:k]
    return float(np.mean(y_true[top_idx] == 1))


def recompute_derived_columns(df_in: pd.DataFrame) -> pd.DataFrame:
    out = df_in.copy()
    eps = 1e-3

    x1 = out["X1"] if "X1" in out.columns else 0.0
    x2 = out["X2"] if "X2" in out.columns else 0.0
    x3 = out["X3"] if "X3" in out.columns else 0.0
    x4 = out["X4"] if "X4" in out.columns else 0.0
    x5 = out["X5"] if "X5" in out.columns else 0.0
    x6 = out["X6"] if "X6" in out.columns else 0.0
    x7 = out["X7"] if "X7" in out.columns else 0.0
    x9 = out["X9"] if "X9" in out.columns else 0.0
    x10 = out["X10"] if "X10" in out.columns else 0.0
    x11 = out["X11"] if "X11" in out.columns else 0.0
    x14 = out["X14"] if "X14" in out.columns else 0.0
    x18 = out["X18"] if "X18" in out.columns else 0.0

    abs_x14 = x14.abs() if isinstance(x14, pd.Series) else abs(x14)
    abs_x10 = x10.abs() if isinstance(x10, pd.Series) else abs(x10)
    abs_x3 = x3.abs() if isinstance(x3, pd.Series) else abs(x3)
    abs_x2 = x2.abs() if isinstance(x2, pd.Series) else abs(x2)
    abs_x9 = x9.abs() if isinstance(x9, pd.Series) else abs(x9)

    if "ratio_1" in out.columns:
        out["ratio_1"] = (x6 + x11) / (abs_x14 + abs_x10 + eps)
    if "ratio_2" in out.columns:
        out["ratio_2"] = (x1 - x4) / (abs_x14 + eps)
    if "ratio_3" in out.columns:
        out["ratio_3"] = (x14 + x18) / (abs_x10 + abs_x3 + eps)
    if "ratio_4" in out.columns:
        out["ratio_4"] = x6 / (abs_x2 + abs_x9 + eps)
    if "ratio_5" in out.columns:
        out["ratio_5"] = (x7 - x5) / (abs_x2 + eps)
    if "negative_metrics_count" in out.columns:
        raw_x_cols = [c for c in [f"X{i}" for i in range(1, 17)] + ["X18"] if c in out.columns]
        if raw_x_cols:
            out["negative_metrics_count"] = (out[raw_x_cols] < 0).sum(axis=1)

    return out


def sync_yoy_pct_from_diff(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
    out = df_in.copy()
    diff_col = f"{col}_yoy_diff"
    pct_col = f"{col}_yoy_pct"
    if col in out.columns and diff_col in out.columns and pct_col in out.columns:
        prev = out[col] - out[diff_col]
        out[pct_col] = (out[diff_col] / (prev.abs() + 1.0)).clip(-5, 5)
    return out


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


def enrich_single_company_row(base_row: dict, reference_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    medians = reference_df.select_dtypes(include=[np.number]).median().to_dict()
    row = {}

    for col in feature_cols:
        if col in base_row:
            row[col] = float(base_row[col])
        else:
            row[col] = float(medians.get(col, 0.0))

    df_row = pd.DataFrame([row])
    for y_col in ["X1", "X6"]:
        if f"{y_col}_yoy_diff" in base_row:
            df_row = sync_yoy_pct_from_diff(df_row, y_col)
    df_row = recompute_derived_columns(df_row)
    return df_row[feature_cols]


def apply_sensitivity_to_df(
    base_X: pd.DataFrame,
    shift_X1_pct: float,
    shift_X14_X18_pct: float,
    shift_X6_X11_pct: float,
) -> pd.DataFrame:
    sim_X = base_X.copy()
    sim_X = shift_feature(sim_X, "X1", shift_X1_pct)
    sim_X = shift_feature(sim_X, "X6", shift_X6_X11_pct)
    sim_X = shift_feature(sim_X, "X11", shift_X6_X11_pct)
    sim_X = shift_feature(sim_X, "X14", shift_X14_X18_pct)
    sim_X = shift_feature(sim_X, "X18", shift_X14_X18_pct)
    sim_X = recompute_derived_columns(sim_X)
    return sim_X


def classify_risk_tier(score: float, tiers: dict) -> str:
    top5 = tiers.get("top5_cutoff", 0.75)
    top20 = tiers.get("top20_cutoff", 0.50)
    if score >= top5:
        return f"Top 5% OOF Tier (>= {top5:.3f})"
    if score >= top20:
        return f"Top 20% OOF Tier (>= {top20:.3f})"
    return f"Below Top 20% OOF Tier (< {top20:.3f})"


def predict_unsupervised_group(company_df: pd.DataFrame, km_bundle: dict | None) -> str:
    if km_bundle is None:
        return "Not Available"
    cols = km_bundle["feature_cols"]
    if not set(cols).issubset(company_df.columns):
        return "Not Available"
    x_log = company_df[cols].apply(lambda s: np.sign(s) * np.log1p(np.abs(s)))
    x_scaled = km_bundle["scaler"].transform(x_log)
    raw_c = int(km_bundle["kmeans"].predict(x_scaled)[0])
    mapped_c = int(km_bundle["remap"].get(raw_c, raw_c))
    saved_names = km_bundle.get("profile_names", {})
    return saved_names.get(mapped_c, f"Cluster {mapped_c}")


def evaluate_single_algorithm(pipe, X_test: pd.DataFrame, y_test: np.ndarray, tiers: dict) -> dict:
    t0 = time.perf_counter()
    y_scores = pipe.predict_proba(X_test)[:, 1]
    elapsed = time.perf_counter() - t0

    top20_cutoff = tiers.get("top20_cutoff", 0.50)
    top5_cutoff = tiers.get("top5_cutoff", 0.75)

    fpr, tpr, _ = roc_curve(y_test, y_scores)
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_scores)

    return {
        "roc_auc": float(roc_auc_score(y_test, y_scores)),
        "pr_auc": float(average_precision_score(y_test, y_scores)),
        "p_at_5": precision_at_top_k(y_test, y_scores, 0.05),
        "p_at_20": precision_at_top_k(y_test, y_scores, 0.20),
        "top5_share_test": float(np.mean(y_scores >= top5_cutoff)),
        "top20_share_test": float(np.mean(y_scores >= top20_cutoff)),
        "fpr": fpr,
        "tpr": tpr,
        "prec_c": prec_c,
        "rec_c": rec_c,
        "inference_sec": elapsed,
    }


def main():
    st.title("AI Business Failure Predictor & Sensitivity Simulator")
    st.caption("Corporate Financial Distress Modeling, Unsupervised Grouping, XAI & Sensitivity Analysis")

    if not PROCESSED_DATA_PATH.exists() or not (MODELS_DIR / "best_failure_model.joblib").exists():
        st.error("Missing processed dataset or trained model bundle. Run scripts 02 through 05 first.")
        return

    df = load_data()
    bundle = load_model_bundle()
    km_bundle = load_kmeans_bundle()
    best_model_name = bundle["best_model_name"]
    best_pipe = bundle["pipeline"]
    all_pipelines = bundle.get("all_pipelines", {best_model_name: best_pipe})
    feature_cols = bundle["feature_cols"]
    metrics_df = bundle["metrics_df"]
    default_tiers = bundle.get("risk_tiers", {"top5_cutoff": 0.75, "top20_cutoff": 0.50})
    all_risk_tiers = bundle.get("all_risk_tiers", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records", f"{len(df):,}")
    k2.metric("Unique Companies", f"{df['company_name'].nunique():,}")
    k3.metric("Target Rate (Last 2 Yrs Failed)", f"{df['target'].mean() * 100:.2f}%")
    k4.metric("Best Model (CV PR-AUC)", best_model_name)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Overview & EDA",
        "2. Unsupervised Groups (K-Means)",
        "3. Models Runner & XAI",
        "4. Dataset Sensitivity Simulator",
        "5. New Company & Scenarios",
    ])

    with tab1:
        st.subheader("Exploratory Data Analysis & Unit Repair")
        c1, c2 = st.columns(2)
        p1 = FIGURES_DIR / "01_eda_overview.png"
        p2 = FIGURES_DIR / "02_eda_distributions_and_corr.png"
        if p1.exists():
            c1.image(str(p1), caption="Records & Target Rate Over Time and By Division", width="stretch")
        if p2.exists():
            c2.image(str(p2), caption="Experimental Ratios (ratio_1..ratio_5) & Correlations", width="stretch")

        rep1 = REPORTS_DIR / "eda_summary_report.txt"
        if rep1.exists():
            with st.expander("View Saved EDA Report (eda_summary_report.txt)"):
                st.text(rep1.read_text(encoding="utf-8"))

    with tab2:
        st.subheader("Unsupervised Group Discovery (Descriptive Only)")
        st.caption("Unsupervised grouping is descriptive only; observed failure rates are descriptive and excluded from supervised features.")
        p3 = FIGURES_DIR / "03_kmeans_clusters.png"
        if p3.exists():
            st.image(str(p3), caption="Elbow / Silhouette & PCA Projection", width="stretch")

        k_csv = REPORTS_DIR / "kmeans_clusters_summary.csv"
        if k_csv.exists():
            st.dataframe(pd.read_csv(k_csv), width="stretch")

        rep2 = REPORTS_DIR / "kmeans_summary_report.txt"
        if rep2.exists():
            with st.expander("View Saved K-Means Report"):
                st.text(rep2.read_text(encoding="utf-8"))

    with tab3:
        st.subheader("Interactive Algorithm Runner & Held-Out Test Ranking Metrics")
        st.write("Model scores reflect imbalanced class weights and are evaluated using ranking metrics (`PR-AUC`, `ROC-AUC`, `Precision@5%`, `Precision@20%`) and each algorithm's own OOF risk tiers.")

        algo_names = list(all_pipelines.keys())
        ctl1, ctl2 = st.columns([3, 1])
        selected_algo = ctl1.selectbox("Choose Algorithm", options=algo_names, index=0)
        algo_tiers = all_risk_tiers.get(selected_algo, default_tiers)
        run_clicked = ctl2.button("▶ Run Algorithm", type="primary", width="stretch")

        if "algo_run_result" not in st.session_state or run_clicked:
            X_test, y_test = get_company_test_split(df, feature_cols)
            chosen_pipe = all_pipelines[selected_algo]
            with st.spinner(f"Running {selected_algo} on held-out test companies..."):
                res = evaluate_single_algorithm(chosen_pipe, X_test, y_test, tiers=algo_tiers)
                st.session_state["algo_run_result"] = {"name": selected_algo, "data": res}
        elif st.session_state["algo_run_result"]["name"] != selected_algo:
            X_test, y_test = get_company_test_split(df, feature_cols)
            chosen_pipe = all_pipelines[selected_algo]
            res = evaluate_single_algorithm(chosen_pipe, X_test, y_test, tiers=algo_tiers)
            st.session_state["algo_run_result"] = {"name": selected_algo, "data": res}

        active = st.session_state["algo_run_result"]
        res = active["data"]

        st.markdown(
            f"### Results for: **{active['name']}** "
            f"(Runtime = `{res['inference_sec']:.2f}s` | "
            f"{active['name']} OOF Top-20% Cutoff = `{algo_tiers['top20_cutoff']:.3f}` | "
            f"OOF Top-5% Cutoff = `{algo_tiers['top5_cutoff']:.3f}`)"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test PR-AUC", f"{res['pr_auc']:.4f}")
        m2.metric("Test ROC-AUC", f"{res['roc_auc']:.4f}")
        m3.metric("Precision @ Top 5%", f"{res['p_at_5']:.4f}")
        m4.metric("Precision @ Top 20%", f"{res['p_at_20']:.4f}")

        curve_col, tier_col = st.columns([1.5, 1])

        with curve_col:
            roc_fig = go.Figure()
            roc_fig.add_trace(go.Scatter(
                x=res["fpr"], y=res["tpr"],
                mode="lines", name=f"ROC (AUC={res['roc_auc']:.3f})",
                line=dict(color="#1d4ed8", width=2.5),
            ))
            roc_fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1],
                mode="lines", name="Random Baseline",
                line=dict(color="#94a3b8", dash="dash"),
            ))
            roc_fig.update_layout(
                title=f"ROC Curve — {active['name']}",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=255,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(roc_fig, width="stretch")

            pr_fig = go.Figure()
            pr_fig.add_trace(go.Scatter(
                x=res["rec_c"], y=res["prec_c"],
                mode="lines", name=f"PR (AP={res['pr_auc']:.3f})",
                line=dict(color="#059669", width=2.5),
            ))
            pr_fig.update_layout(
                title=f"Precision-Recall Curve — {active['name']}",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=255,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(pr_fig, width="stretch")

        with tier_col:
            st.markdown(f"**{active['name']} OOF Risk Tier Coverage on Test Set**")
            tier_df = pd.DataFrame({
                "Risk Tier": ["Top 5% OOF Tier", "Top 20% OOF Tier", "Remaining (< Top 20%)"],
                "Test Share (%)": [
                    round(res["top5_share_test"] * 100, 2),
                    round(res["top20_share_test"] * 100, 2),
                    round((1.0 - res["top20_share_test"]) * 100, 2),
                ],
            })
            st.dataframe(tier_df, width="stretch", hide_index=True)

        st.divider()
        st.subheader("Models Summary Table & Saved Project Figures")
        st.dataframe(metrics_df, width="stretch")

        g1, g2, g3 = st.columns(3)
        p4 = FIGURES_DIR / "04_models_roc_and_pr.png"
        p5 = FIGURES_DIR / "05_models_metrics_and_cm.png"
        p6 = FIGURES_DIR / "06_xai_top_drivers.png"
        if p4.exists():
            g1.image(str(p4), caption="ROC & PR Curves", width="stretch")
        if p5.exists():
            g2.image(str(p5), caption="Ranking Metrics & Top-20% Tier Matrix", width="stretch")
        if p6.exists():
            g3.image(str(p6), caption="Top 15 Risk Drivers (Held-Out Test)", width="stretch")

    with tab4:
        st.subheader("Interactive Sensitivity Simulator (Mid-to-High Scored Records)")
        st.caption("Defaults to records in the [0.45, 0.90] score band (when available) so parameter shifts are clearly observable. Shifts use absolute values (`abs()`) and recompute YoY and negative-metric counts.")
        cand_df = score_mid_risk_records(df, best_pipe, feature_cols, top_n=300)
        options = [
            f"{r.company_name} | FY {int(r.fyear)} | {r.Division} | Risk Score: {r.risk_score * 100:.1f}%"
            for r in cand_df.itertuples()
        ]
        selected_idx = st.selectbox(
            "Select a Company-Year Record",
            options=range(len(options)),
            format_func=lambda i: options[i],
            key="existing_company_select",
        )
        selected_row = cand_df.iloc[[selected_idx]]
        base_X_ex = selected_row[feature_cols].copy()

        s1, s2, s3 = st.columns(3)
        shift_X1_pct = s1.slider("shift_X1_pct (% of |X1|)", min_value=-50, max_value=100, value=25, step=5, key="ex_x1")
        shift_X14_X18_pct = s2.slider("shift_X14_X18_pct (% of abs)", min_value=-80, max_value=50, value=-20, step=5, key="ex_debt")
        shift_X6_X11_pct = s3.slider("shift_X6_X11_pct (% of abs)", min_value=-50, max_value=100, value=20, step=5, key="ex_prof")

        sim_X_ex = apply_sensitivity_to_df(base_X_ex, shift_X1_pct, shift_X14_X18_pct, shift_X6_X11_pct)
        s_before = float(best_pipe.predict_proba(base_X_ex)[:, 1][0])
        s_after = float(best_pipe.predict_proba(sim_X_ex)[:, 1][0])
        ex_tiers = all_risk_tiers.get(best_model_name, default_tiers)

        m1, m2, m3 = st.columns(3)
        m1.metric("Risk Score Before Shift", f"{s_before * 100:.2f}%", help=classify_risk_tier(s_before, ex_tiers))
        m2.metric(
            "Risk Score After Shift",
            f"{s_after * 100:.2f}%",
            delta=f"{(s_after - s_before) * 100:.2f} pts",
            delta_color="inverse",
            help=classify_risk_tier(s_after, ex_tiers),
        )
        rel_drop = ((s_before - s_after) / max(s_before, 1e-6)) * 100.0
        m3.metric("Relative Score Change", f"{rel_drop:.1f}%")

        fig = go.Figure(data=[
            go.Bar(
                name="Sensitivity Comparison",
                x=["Baseline Score", "After Sensitivity Shift"],
                y=[s_before * 100, s_after * 100],
                marker_color=["#dc2626", "#16a34a"],
                text=[f"{s_before * 100:.1f}%", f"{s_after * 100:.1f}%"],
                textposition="auto",
            )
        ])
        fig.update_layout(
            title="Model Risk Score Before vs. After Parameter Shift",
            yaxis_title="Model Risk Score (%)",
            yaxis_range=[0, max(s_before * 100, s_after * 100, 15) * 1.2],
            height=380,
        )
        st.plotly_chart(fig, width="stretch")

    with tab5:
        st.subheader("Evaluate a New Company & Compare Sensitivity Scenarios")
        st.warning("Dataset structure note: `years_observed` reflects how many years a company appears in this dataset (from 1999), not true company age. Single-year inputs use reference medians for missing history unless provided below.")

        preset_mode = st.radio(
            "Quick Preset Starting Values (Repaired Units)",
            ["High-Risk / Distressed Example", "Healthy / Low-Risk Example", "Dataset Median"],
            horizontal=True,
        )

        if preset_mode == "Healthy / Low-Risk Example":
            ref_slice = df[df["target"] == 0].median(numeric_only=True)
        elif preset_mode == "High-Risk / Distressed Example":
            ref_slice = df[df["target"] == 1].median(numeric_only=True)
        else:
            ref_slice = df.median(numeric_only=True)

        divisions = sorted(df["Division"].dropna().unique().tolist())

        with st.form("new_company_form"):
            c_meta1, c_meta2, c_meta3 = st.columns(3)
            comp_name = c_meta1.text_input("New Company Name", value="Apex Industrial Corp")
            fyear_val = c_meta2.number_input("Fiscal Year", min_value=1990, max_value=2030, value=2025, step=1)
            div_val = c_meta3.selectbox("Industry Division", options=divisions if divisions else ["C"])

            st.markdown("**Key Financial Inputs (X1..X18 Repaired Scale)**")
            f1, f2, f3, f4 = st.columns(4)
            x1_val = f1.number_input("X1", value=float(ref_slice.get("X1", 100.0)), format="%.4f")
            x6_val = f2.number_input("X6", value=float(ref_slice.get("X6", 10.0)), format="%.4f")
            x10_val = f3.number_input("X10", value=float(ref_slice.get("X10", 500.0)), format="%.4f")
            x14_val = f4.number_input("X14", value=float(ref_slice.get("X14", 120.0)), format="%.4f")

            f5, f6, f7, f8 = st.columns(4)
            x2_val = f5.number_input("X2", value=float(ref_slice.get("X2", 200.0)), format="%.4f")
            x4_val = f6.number_input("X4", value=float(ref_slice.get("X4", 50.0)), format="%.4f")
            x11_val = f7.number_input("X11", value=float(ref_slice.get("X11", 25.0)), format="%.4f")
            x18_val = f8.number_input("X18", value=float(ref_slice.get("X18", 250.0)), format="%.4f")

            with st.expander("More Raw Indicators (X3, X5, X7, X8, X9, X12-X16)"):
                e1, e2, e3, e4 = st.columns(4)
                extra_vals = {}
                for idx, col_name in enumerate(["X3", "X5", "X7", "X8", "X9", "X12", "X13", "X15", "X16"]):
                    target_col = [e1, e2, e3, e4][idx % 4]
                    extra_vals[col_name] = target_col.number_input(
                        col_name, value=float(ref_slice.get(col_name, 0.0)), format="%.4f", key=f"new_{col_name}"
                    )

            with st.expander("Optional History & YoY Overrides (Prior Year Context)"):
                h1, h2, h3 = st.columns(3)
                years_obs_val = h1.number_input(
                    "years_observed",
                    min_value=1,
                    max_value=50,
                    value=int(max(1, round(float(ref_slice.get("years_observed", 3.0))))),
                    step=1,
                )
                x1_yoy_diff_val = h2.number_input("X1_yoy_diff", value=float(ref_slice.get("X1_yoy_diff", 0.0)), format="%.4f")
                x6_yoy_diff_val = h3.number_input("X6_yoy_diff", value=float(ref_slice.get("X6_yoy_diff", 0.0)), format="%.4f")

            st.markdown("**Custom Sensitivity Scenario (% Shift of Absolute Values)**")
            sc1, sc2, sc3 = st.columns(3)
            custom_x1 = sc1.slider("shift_X1_pct (%)", -50, 100, 30, 5)
            custom_debt = sc2.slider("shift_X14_X18_pct (%)", -80, 50, -25, 5)
            custom_prof = sc3.slider("shift_X6_X11_pct (%)", -50, 100, 25, 5)

            submitted = st.form_submit_button("Score & Simulate Scenarios")

        if submitted:
            div_code = 0
            if "Division_code" in df.columns and "Division" in df.columns:
                matched = df.loc[df["Division"] == div_val, "Division_code"]
                if len(matched) > 0:
                    div_code = int(matched.iloc[0])

            payload = {
                "X1": x1_val, "X2": x2_val, "X4": x4_val,
                "X6": x6_val, "X10": x10_val, "X11": x11_val,
                "X14": x14_val, "X18": x18_val,
                "years_observed": float(years_obs_val),
                "X1_yoy_diff": float(x1_yoy_diff_val),
                "X6_yoy_diff": float(x6_yoy_diff_val),
                "Division_code": div_code,
            }
            payload.update(extra_vals)

            new_company_X = enrich_single_company_row(payload, df, feature_cols)
            base_score = float(best_pipe.predict_proba(new_company_X)[:, 1][0])
            group_label = predict_unsupervised_group(new_company_X, km_bundle)
            new_tiers = all_risk_tiers.get(best_model_name, default_tiers)
            tier_label = classify_risk_tier(base_score, new_tiers)

            scenarios = [
                ("Baseline (Current)", 0.0, 0.0, 0.0),
                ("Mild Shift", 15.0, -10.0, 10.0),
                ("Moderate Shift", 25.0, -20.0, 20.0),
                ("Strong Shift", 45.0, -35.0, 35.0),
                ("Custom Scenario", float(custom_x1), float(custom_debt), float(custom_prof)),
            ]

            scen_rows = []
            for s_name, x1_s, d_s, p_s in scenarios:
                sim_df = apply_sensitivity_to_df(new_company_X, x1_s, d_s, p_s)
                s_prob = float(best_pipe.predict_proba(sim_df)[:, 1][0])
                diff_pts = (s_prob - base_score) * 100.0
                scen_rows.append({
                    "Scenario": s_name,
                    "shift_X1_pct": x1_s,
                    "shift_X14_X18_pct": d_s,
                    "shift_X6_X11_pct": p_s,
                    "Risk_Score_%": round(s_prob * 100, 2),
                    "Change_vs_Baseline_pts": round(diff_pts, 2),
                })

            scen_table = pd.DataFrame(scen_rows)

            st.success(f"Evaluation Complete for **{comp_name}** (FY {int(fyear_val)}, Division: {div_val}) — {tier_label}")
            m_a, m_b, m_c = st.columns(3)
            m_a.metric("Baseline Risk Score", f"{base_score * 100:.2f}%")
            lowest_scen_score = scen_table["Risk_Score_%"].min()
            m_b.metric("Lowest Simulated Score", f"{lowest_scen_score:.2f}%")
            m_c.metric("Unsupervised Group", group_label)

            st.dataframe(scen_table, width="stretch")

            bar_colors = [
                "#dc2626" if val >= base_score * 100 else "#2563eb"
                for val in scen_table["Risk_Score_%"]
            ]
            scen_fig = go.Figure(data=[
                go.Bar(
                    x=scen_table["Scenario"],
                    y=scen_table["Risk_Score_%"],
                    marker_color=bar_colors,
                    text=[f"{v:.2f}%" for v in scen_table["Risk_Score_%"]],
                    textposition="auto",
                )
            ])
            scen_fig.update_layout(
                title=f"Sensitivity Scenario Comparison for {comp_name}",
                yaxis_title="Model Risk Score (%)",
                yaxis_range=[0, max(scen_table["Risk_Score_%"].max(), 15) * 1.2],
                height=400,
            )
            st.plotly_chart(scen_fig, width="stretch")


if __name__ == "__main__":
    main()