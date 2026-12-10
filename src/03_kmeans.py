import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from config import BASE_DIR, PROCESSED_DATA_PATH, MODELS_DIR, FIGURES_DIR, RANDOM_STATE

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("talk", font_scale=0.85)
REPORTS_DIR = BASE_DIR / "reports"


def signed_log1p(x: pd.Series) -> pd.Series:
    return np.sign(x) * np.log1p(np.abs(x))


def run_kmeans(df: pd.DataFrame):
    df = df.copy()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols = [
        "X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8", "X9",
        "X10", "X11", "X12", "X13", "X14", "X15", "X16", "X18",
        "ratio_1", "ratio_2", "ratio_3",
        "ratio_4", "ratio_5", "negative_metrics_count",
    ]

    X_log = df[feature_cols].apply(signed_log1p)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X_log)

    rng = np.random.RandomState(RANDOM_STATE)
    sample_idx = rng.choice(len(X_scaled), size=min(12000, len(X_scaled)), replace=False)
    X_sample = X_scaled[sample_idx]

    k_range = list(range(2, 8))
    inertias, silhouettes = [], []
    for k in k_range:
        km_tmp = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels_tmp = km_tmp.fit_predict(X_sample)
        inertias.append(km_tmp.inertia_)
        silhouettes.append(silhouette_score(X_sample, labels_tmp))

    best_idx = int(np.argmax(silhouettes))
    optimal_k = int(k_range[best_idx])

    kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=15)
    raw_clusters = kmeans.fit_predict(X_scaled)

    # ترتيب وصفي للمجموعات حسب معدل الفشل الفعلي في البيانات (لا يُستخدم في تدريب نماذج التصنيف)
    tmp_series = pd.Series(raw_clusters, index=df.index)
    order = df.groupby(tmp_series)["target"].mean().sort_values().index.tolist()
    remap = {old_c: new_c for new_c, old_c in enumerate(order)}

    df["risk_cluster"] = tmp_series.map(remap)
    cluster_rates = df.groupby("risk_cluster")["target"].mean().to_dict()
    profile_names = {
        idx: f"Cluster {idx} (Obs. Fail: {cluster_rates.get(idx, 0.0) * 100:.2f}%)"
        for idx in range(optimal_k)
    }
    df["risk_profile_name"] = df["risk_cluster"].map(profile_names)

    high_risk_center = kmeans.cluster_centers_[order[-1]]
    df["dist_to_distress_center"] = np.linalg.norm(X_scaled - high_risk_center, axis=1)

    summary_df = (
        df.groupby(["risk_cluster", "risk_profile_name"])["target"]
        .agg(
            records="count",
            failed_records="sum",
            failure_rate_pct=lambda s: round(s.mean() * 100, 2),
        )
        .reset_index()
        .sort_values("risk_cluster")
    )
    summary_df.to_csv(REPORTS_DIR / "kmeans_clusters_summary.csv", index=False)

    scores_table = pd.DataFrame({
        "K": k_range,
        "Inertia": [round(v, 2) for v in inertias],
        "Silhouette": [round(v, 4) for v in silhouettes],
    })

    report_lines = [
        "=== K-MEANS UNSUPERVISED GROUP DISCOVERY REPORT (DESCRIPTIVE) ===",
        "Note: Unsupervised clustering is descriptive only; risk_cluster and dist_to_distress_center are excluded from supervised models.",
        f"Optimal K Selected (by max Silhouette): {optimal_k}",
        f"Total Records Segmented: {len(df):,}",
        "",
        "--- K Search Scores ---",
        scores_table.to_string(index=False),
        "",
        "--- Cluster Descriptive Summary (Ordered by Observed Failure Rate) ---",
        summary_df.to_string(index=False),
        "",
        "--- Generated Figure ---",
        "reports/figures/03_kmeans_clusters.png",
    ]
    (REPORTS_DIR / "kmeans_summary_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    # --- رسمة 03_kmeans_clusters.png ---
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    ax_e = axes[0]
    ax_s = ax_e.twinx()
    ax_e.plot(k_range, inertias, "o-", color="#1e40af", linewidth=2.5, label="Inertia")
    ax_s.plot(k_range, silhouettes, "s--", color="#059669", linewidth=2.5, label="Silhouette")
    ax_e.axvline(optimal_k, color="#dc2626", linestyle=":", linewidth=2, label=f"Selected K={optimal_k}")
    ax_e.set_title("K-Means: Elbow & Silhouette Score", fontweight="bold")
    ax_e.set_xlabel("Number of Clusters (K)")
    ax_e.set_ylabel("Inertia", color="#1e40af")
    ax_s.set_ylabel("Silhouette Score", color="#059669")
    ax_e.grid(False)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    plot_df = pd.DataFrame({
        "PC1": coords[:, 0],
        "PC2": coords[:, 1],
        "Cluster": df["risk_profile_name"],
    }).sample(n=min(8000, len(df)), random_state=RANDOM_STATE)

    base_palette = ["#16a34a", "#eab308", "#f97316", "#dc2626", "#7c3aed", "#0284c7", "#0d9488"]
    palette_k = base_palette[:optimal_k]
    sns.scatterplot(
        data=plot_df, x="PC1", y="PC2", hue="Cluster",
        hue_order=sorted(df["risk_profile_name"].unique()),
        palette=palette_k, alpha=0.6, s=22, ax=axes[1]
    )
    axes[1].set_xlim(plot_df["PC1"].quantile(0.01), plot_df["PC1"].quantile(0.99))
    axes[1].set_ylim(plot_df["PC2"].quantile(0.01), plot_df["PC2"].quantile(0.99))
    axes[1].set_title("PCA Projection of Unsupervised Groups", fontweight="bold")
    axes[1].legend(title="Group (Descriptive)", loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "03_kmeans_clusters.png", dpi=300)
    plt.close()

    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "remap": remap,
            "profile_names": profile_names,
            "optimal_k": optimal_k,
            "feature_cols": feature_cols,
        },
        MODELS_DIR / "kmeans_bundle.joblib",
    )
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"K-Means completed with optimal_k={optimal_k}. Report, figure, and bundle saved.")


if __name__ == "__main__":
    df_in = pd.read_csv(PROCESSED_DATA_PATH)
    run_kmeans(df_in)