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
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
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
    page_title="AI Business Failure Predictor & Recovery Simulator",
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
def get_company_test_split(_df: pd.DataFrame, feature_cols: list):
    X = _df[feature_cols].copy()
    y = _df["target"].astype(int).values
    groups = _df["company_name"].values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    _, test_idx = next(gss.split(X, y, groups=groups))
    return X.iloc[test_idx].copy(), y[test_idx]


def enrich_single_company_row(base_row: dict, reference_df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    medians = reference_df.select_dtypes(include=[np.number]).median().to_dict()
    row = {}

    for col in feature_cols:
        if col in base_row:
            row[col] = float(base_row[col])
        else:
            row[col] = float(medians.get(col, 0.0))

    eps = 1e-3
    x1 = row.get("X1", 0.0)
    x2 = row.get("X2", 0.0)
    x3 = row.get("X3", 0.0)
    x4 = row.get("X4", 0.0)
    x5 = row.get("X5", 0.0)
    x6 = row.get("X6", 0.0)
    x7 = row.get("X7", 0.0)
    x9 = row.get("X9", 0.0)
    x10 = row.get("X10", 0.0)
    x11 = row.get("X11", 0.0)
    x14 = row.get("X14", 0.0)
    x18 = row.get("X18", 0.0)

    if "net_balance_ratio" in row:
        row["net_balance_ratio"] = (x6 + x11) / (abs(x14) + abs(x10) + eps)
    if "liquidity_buffer" in row:
        row["liquidity_buffer"] = (x1 - x4) / (abs(x14) + eps)
    if "debt_pressure_ratio" in row:
        row["debt_pressure_ratio"] = (x14 + x18) / (abs(x10) + abs(x3) + eps)
    if "profit_to_revenue_proxy" in row:
        row["profit_to_revenue_proxy"] = x6 / (abs(x2) + abs(x9) + eps)
    if "operating_efficiency" in row:
        row["operating_efficiency"] = (x7 - x5) / (abs(x2) + eps)
    if "negative_metrics_count" in row:
        raw_x_keys = [f"X{i}" for i in range(1, 17)] + ["X18"]
        row["negative_metrics_count"] = float(sum(1 for k in raw_x_keys if row.get(k, 0.0) < 0.0))

    return pd.DataFrame([row])[feature_cols]


def apply_scenario_to_df(base_X: pd.DataFrame, liq_pct: float, debt_pct: float, prof_pct: float) -> pd.DataFrame:
    sim_X = base_X.copy()

    if "X1" in sim_X.columns:
        sim_X["X1"] = sim_X["X1"] * (1.0 + liq_pct / 100.0)
    if "X6" in sim_X.columns:
        sim_X["X6"] = sim_X["X6"] * (1.0 + prof_pct / 100.0)
    if "X11" in sim_X.columns:
        sim_X["X11"] = sim_X["X11"] * (1.0 + prof_pct / 100.0)
    if "X14" in sim_X.columns:
        sim_X["X14"] = sim_X["X14"] * (1.0 - debt_pct / 100.0)
    if "X18" in sim_X.columns:
        sim_X["X18"] = sim_X["X18"] * (1.0 - debt_pct / 100.0)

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
    if "negative_metrics_count" in sim_X.columns:
        raw_x_cols = [c for c in [f"X{i}" for i in range(1, 17)] + ["X18"] if c in sim_X.columns]
        sim_X["negative_metrics_count"] = (sim_X[raw_x_cols] < 0).sum(axis=1)

    return sim_X


def predict_risk_cluster(company_df: pd.DataFrame, km_bundle: dict | None) -> str:
    if km_bundle is None:
        return "Not Available"
    cols = km_bundle["feature_cols"]
    if not set(cols).issubset(company_df.columns):
        return "Not Available"
    x_log = company_df[cols].apply(lambda s: np.sign(s) * np.log1p(np.abs(s)))
    x_scaled = km_bundle["scaler"].transform(x_log)
    raw_c = int(km_bundle["kmeans"].predict(x_scaled)[0])
    mapped_c = int(km_bundle["remap"].get(raw_c, raw_c))
    labels = {
        0: "C0: Low Risk / Stable",
        1: "C1: Moderate / Watchlist",
        2: "C2: Elevated Stress",
        3: "C3: High Distress Zone",
    }
    return labels.get(mapped_c, f"Cluster {mapped_c}")


def evaluate_single_algorithm(pipe, X_test: pd.DataFrame, y_test: np.ndarray, threshold: float = 0.50) -> dict:
    t0 = time.perf_counter()
    y_proba = pipe.predict_proba(X_test)[:, 1]
    elapsed = time.perf_counter() - t0
    y_pred = (y_proba >= threshold).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    prec_c, rec_c, _ = precision_recall_curve(y_test, y_proba)

    return {
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "pr_auc": float(average_precision_score(y_test, y_proba)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "cm": cm,
        "fpr": fpr,
        "tpr": tpr,
        "prec_c": prec_c,
        "rec_c": rec_c,
        "inference_sec": elapsed,
    }


def main():
    st.title("AI Business Failure Predictor & Recovery Simulator")
    st.caption("End-to-End Financial Distress Analysis, Risk Segmentation, Explainable AI & Recovery Simulation")

    if not PROCESSED_DATA_PATH.exists() or not (MODELS_DIR / "best_failure_model.joblib").exists():
        st.error("Missing processed dataset or trained model bundle. Run scripts 01 through 05 first.")
        return

    df = load_data()
    bundle = load_model_bundle()
    km_bundle = load_kmeans_bundle()
    best_model_name = bundle["best_model_name"]
    best_pipe = bundle["pipeline"]
    all_pipelines = bundle.get("all_pipelines", {best_model_name: best_pipe})
    feature_cols = bundle["feature_cols"]
    metrics_df = bundle["metrics_df"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Records", f"{len(df):,}")
    k2.metric("Unique Companies", f"{df['company_name'].nunique():,}")
    k3.metric("Failure Rate", f"{df['target'].mean() * 100:.2f}%")
    k4.metric("Best Model (PR-AUC)", best_model_name)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "1. Overview & EDA",
        "2. K-Means Risk Clusters",
        "3. Models Runner & XAI",
        "4. Existing Companies Simulator",
        "5. New Company & Scenarios",
    ])

    with tab1:
        st.subheader("Exploratory Data Analysis")
        c1, c2 = st.columns(2)
        p1 = FIGURES_DIR / "01_eda_overview.png"
        p2 = FIGURES_DIR / "02_eda_distributions_and_corr.png"
        if p1.exists():
            c1.image(str(p1), caption="Failure Rate Over Time & By Industry Division", use_container_width=True)
        if p2.exists():
            c2.image(str(p2), caption="Financial Ratios Distribution & Correlation Heatmap", use_container_width=True)

        rep1 = REPORTS_DIR / "eda_summary_report.txt"
        if rep1.exists():
            with st.expander("View Saved EDA Report (eda_summary_report.txt)"):
                st.text(rep1.read_text(encoding="utf-8"))

    with tab2:
        st.subheader("K-Means Financial Risk Segmentation")
        p3 = FIGURES_DIR / "03_kmeans_clusters.png"
        if p3.exists():
            st.image(str(p3), caption="Elbow / Silhouette & PCA Cluster Projection", use_container_width=True)

        k_csv = REPORTS_DIR / "kmeans_clusters_summary.csv"
        if k_csv.exists():
            st.dataframe(pd.read_csv(k_csv), use_container_width=True)

        rep2 = REPORTS_DIR / "kmeans_summary_report.txt"
        if rep2.exists():
            with st.expander("View Saved K-Means Report"):
                st.text(rep2.read_text(encoding="utf-8"))

    with tab3:
        st.subheader("Interactive Algorithm Runner, Confusion Matrix & Charts")
        st.write("Select any algorithm used in the project and click **Run Algorithm** to execute inference on the held-out company test set and inspect all metrics, confusion matrix, and curves.")

        algo_names = list(all_pipelines.keys())
        ctl1, ctl2, ctl3 = st.columns([2, 1, 1])
        selected_algo = ctl1.selectbox("Choose Algorithm", options=algo_names, index=0)
        thresh_val = ctl2.slider("Classification Threshold", min_value=0.10, max_value=0.90, value=0.50, step=0.05)
        run_clicked = ctl3.button("▶ Run Algorithm", type="primary", use_container_width=True)

        if "algo_run_result" not in st.session_state or run_clicked:
            X_test, y_test = get_company_test_split(df, feature_cols)
            chosen_pipe = all_pipelines[selected_algo]
            with st.spinner(f"Running {selected_algo} on test companies..."):
                res = evaluate_single_algorithm(chosen_pipe, X_test, y_test, threshold=thresh_val)
                st.session_state["algo_run_result"] = {"name": selected_algo, "thresh": thresh_val, "data": res}
        elif (
            st.session_state["algo_run_result"]["name"] != selected_algo
            or st.session_state["algo_run_result"]["thresh"] != thresh_val
        ):
            X_test, y_test = get_company_test_split(df, feature_cols)
            chosen_pipe = all_pipelines[selected_algo]
            res = evaluate_single_algorithm(chosen_pipe, X_test, y_test, threshold=thresh_val)
            st.session_state["algo_run_result"] = {"name": selected_algo, "thresh": thresh_val, "data": res}

        active = st.session_state["algo_run_result"]
        res = active["data"]
        cm = res["cm"]
        tn, fp, fn, tp = cm.ravel()

        st.markdown(f"### Results for: **{active['name']}** (Threshold = `{active['thresh']:.2f}` | Runtime = `{res['inference_sec']:.2f}s`)")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("ROC-AUC", f"{res['roc_auc']:.4f}")
        m2.metric("PR-AUC", f"{res['pr_auc']:.4f}")
        m3.metric("F1-Score", f"{res['f1']:.4f}")
        m4.metric("Precision", f"{res['precision']:.4f}")
        m5.metric("Recall", f"{res['recall']:.4f}")

        cm_col, curve_col = st.columns([1, 1.35])

        with cm_col:
            st.markdown("**Confusion Matrix**")
            cm_fig = go.Figure(data=go.Heatmap(
                z=cm,
                x=["Predicted Alive (0)", "Predicted Failed (1)"],
                y=["Actual Alive (0)", "Actual Failed (1)"],
                text=cm,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            ))
            cm_fig.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20))
            st.plotly_chart(cm_fig, use_container_width=True)

            cm_breakdown = pd.DataFrame({
                "Outcome": ["True Negative (TN)", "False Positive (FP)", "False Negative (FN)", "True Positive (TP)"],
                "Count": [int(tn), int(fp), int(fn), int(tp)],
            })
            st.dataframe(cm_breakdown, use_container_width=True, hide_index=True)

        with curve_col:
            st.markdown("**ROC & Precision-Recall Curves**")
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
                height=260,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(roc_fig, use_container_width=True)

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
                height=260,
                margin=dict(l=20, r=20, t=40, b=20),
            )
            st.plotly_chart(pr_fig, use_container_width=True)

        st.divider()
        st.subheader("All 6 Models Summary Table & Saved Project Figures")
        st.dataframe(metrics_df, use_container_width=True)

        g1, g2, g3 = st.columns(3)
        p4 = FIGURES_DIR / "04_models_roc_and_pr.png"
        p5 = FIGURES_DIR / "05_models_metrics_and_cm.png"
        p6 = FIGURES_DIR / "06_xai_top_drivers.png"
        if p4.exists():
            g1.image(str(p4), caption="All Models ROC & PR Curves", use_container_width=True)
        if p5.exists():
            g2.image(str(p5), caption="Metrics & Best Model Confusion Matrix", use_container_width=True)
        if p6.exists():
            g3.image(str(p6), caption="Top 15 Risk Drivers (XAI)", use_container_width=True)

    with tab4:
        st.subheader("Interactive Recovery Simulator (Dataset Records)")
        high_risk_df = df.sort_values("target", ascending=False).head(300)
        options = [
            f"{r.company_name} | FY {int(r.fyear)} | {r.Division}"
            for r in high_risk_df.itertuples()
        ]
        selected_idx = st.selectbox(
            "Select a Company-Year Record to Simulate",
            options=range(len(options)),
            format_func=lambda i: options[i],
            key="existing_company_select",
        )
        selected_row = high_risk_df.iloc[[selected_idx]]
        base_X_ex = selected_row[feature_cols].copy()

        s1, s2, s3 = st.columns(3)
        liq_pct = s1.slider("Liquidity Boost (X1 %)", min_value=0, max_value=100, value=25, step=5, key="ex_liq")
        debt_pct = s2.slider("Debt Reduction (X14 & X18 %)", min_value=0, max_value=80, value=20, step=5, key="ex_debt")
        prof_pct = s3.slider("Profitability Boost (X6 & X11 %)", min_value=0, max_value=100, value=20, step=5, key="ex_prof")

        sim_X_ex = apply_scenario_to_df(base_X_ex, liq_pct, debt_pct, prof_pct)
        p_before = float(best_pipe.predict_proba(base_X_ex)[:, 1][0])
        p_after = float(best_pipe.predict_proba(sim_X_ex)[:, 1][0])

        m1, m2, m3 = st.columns(3)
        m1.metric("Failure Probability Before", f"{p_before * 100:.2f}%")
        m2.metric("Failure Probability After", f"{p_after * 100:.2f}%", delta=f"{(p_after - p_before) * 100:.2f} pts", delta_color="inverse")
        rel_drop = ((p_before - p_after) / max(p_before, 1e-6)) * 100.0
        m3.metric("Relative Risk Reduction", f"{rel_drop:.1f}%")

        fig = go.Figure(data=[
            go.Bar(
                name="Scenario Comparison",
                x=["Before Recovery", "After Recovery"],
                y=[p_before * 100, p_after * 100],
                marker_color=["#dc2626", "#16a34a"],
                text=[f"{p_before * 100:.1f}%", f"{p_after * 100:.1f}%"],
                textposition="auto",
            )
        ])
        fig.update_layout(
            title="Predicted Bankruptcy Risk Before vs. After Recovery Plan",
            yaxis_title="Failure Probability (%)",
            yaxis_range=[0, max(p_before * 100, p_after * 100, 15) * 1.2],
            height=380,
        )
        st.plotly_chart(fig, use_container_width=True)

    with tab5:
        st.subheader("Evaluate a New Company & Compare Recovery Scenarios")
        st.write("Enter financial indicators for a new company, inspect its baseline risk, and compare multiple recovery scenarios.")

        preset_mode = st.radio(
            "Quick Preset Starting Values",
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

            st.markdown("**Key Financial Inputs**")
            f1, f2, f3, f4 = st.columns(4)
            x1_val = f1.number_input("X1 (Current Assets / Liquidity)", value=float(ref_slice.get("X1", 100.0)), format="%.4f")
            x6_val = f2.number_input("X6 (Net Income / Profit)", value=float(ref_slice.get("X6", 10.0)), format="%.4f")
            x10_val = f3.number_input("X10 (Total Assets)", value=float(ref_slice.get("X10", 500.0)), format="%.4f")
            x14_val = f4.number_input("X14 (Current Liabilities / Debt)", value=float(ref_slice.get("X14", 120.0)), format="%.4f")

            f5, f6, f7, f8 = st.columns(4)
            x2_val = f5.number_input("X2 (Cost of Goods Sold)", value=float(ref_slice.get("X2", 200.0)), format="%.4f")
            x4_val = f6.number_input("X4 (Inventory)", value=float(ref_slice.get("X4", 50.0)), format="%.4f")
            x11_val = f7.number_input("X11 (Retained Earnings)", value=float(ref_slice.get("X11", 25.0)), format="%.4f")
            x18_val = f8.number_input("X18 (Total Liabilities)", value=float(ref_slice.get("X18", 250.0)), format="%.4f")

            with st.expander("More Financial Indicators (X3, X5, X7, X8, X9, X12-X16)"):
                e1, e2, e3, e4 = st.columns(4)
                extra_vals = {}
                for idx, col_name in enumerate(["X3", "X5", "X7", "X8", "X9", "X12", "X13", "X15", "X16"]):
                    target_col = [e1, e2, e3, e4][idx % 4]
                    extra_vals[col_name] = target_col.number_input(
                        col_name, value=float(ref_slice.get(col_name, 0.0)), format="%.4f", key=f"new_{col_name}"
                    )

            st.markdown("**Custom Scenario Parameters**")
            sc1, sc2, sc3 = st.columns(3)
            custom_liq = sc1.slider("Custom Liquidity Boost (X1 %)", 0, 100, 30, 5)
            custom_debt = sc2.slider("Custom Debt Reduction (X14 & X18 %)", 0, 80, 25, 5)
            custom_prof = sc3.slider("Custom Profitability Boost (X6 & X11 %)", 0, 100, 25, 5)

            submitted = st.form_submit_button("Predict & Simulate Scenarios")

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
                "Division_code": div_code,
            }
            payload.update(extra_vals)

            new_company_X = enrich_single_company_row(payload, df, feature_cols)
            base_prob = float(best_pipe.predict_proba(new_company_X)[:, 1][0])
            cluster_label = predict_risk_cluster(new_company_X, km_bundle)

            scenarios = [
                ("Baseline (Current)", 0.0, 0.0, 0.0),
                ("Conservative Plan", 15.0, 10.0, 10.0),
                ("Balanced Recovery", 25.0, 20.0, 20.0),
                ("Aggressive Turnaround", 45.0, 35.0, 35.0),
                ("Custom Scenario", float(custom_liq), float(custom_debt), float(custom_prof)),
            ]

            scen_rows = []
            for s_name, l_p, d_p, p_p in scenarios:
                sim_df = apply_scenario_to_df(new_company_X, l_p, d_p, p_p)
                s_prob = float(best_pipe.predict_proba(sim_df)[:, 1][0])
                diff_pts = (s_prob - base_prob) * 100.0
                scen_rows.append({
                    "Scenario": s_name,
                    "Liquidity (+%)": l_p,
                    "Debt Cut (-%)": d_p,
                    "Profit (+%)": p_p,
                    "Failure_Prob_%": round(s_prob * 100, 2),
                    "Change_vs_Baseline_pts": round(diff_pts, 2),
                })

            scen_table = pd.DataFrame(scen_rows)

            st.success(f"Evaluation Complete for **{comp_name}** (FY {int(fyear_val)}, Division: {div_val})")
            m_a, m_b, m_c = st.columns(3)
            m_a.metric("Baseline Failure Risk", f"{base_prob * 100:.2f}%")
            best_scen_prob = scen_table["Failure_Prob_%"].min()
            m_b.metric("Lowest Simulated Risk", f"{best_scen_prob:.2f}%")
            m_c.metric("K-Means Risk Segment", cluster_label)

            st.dataframe(scen_table, use_container_width=True)

            bar_colors = [
                "#dc2626" if val >= base_prob * 100 else "#2563eb"
                for val in scen_table["Failure_Prob_%"]
            ]
            scen_fig = go.Figure(data=[
                go.Bar(
                    x=scen_table["Scenario"],
                    y=scen_table["Failure_Prob_%"],
                    marker_color=bar_colors,
                    text=[f"{v:.2f}%" for v in scen_table["Failure_Prob_%"]],
                    textposition="auto",
                )
            ])
            scen_fig.update_layout(
                title=f"Scenario Comparison for {comp_name}",
                yaxis_title="Predicted Failure Probability (%)",
                yaxis_range=[0, max(scen_table["Failure_Prob_%"].max(), 15) * 1.2],
                height=400,
            )
            st.plotly_chart(scen_fig, use_container_width=True)


if __name__ == "__main__":
    main()
