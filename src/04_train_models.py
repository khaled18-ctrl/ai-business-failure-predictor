import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from xgboost import XGBClassifier

from config import BASE_DIR, PROCESSED_DATA_PATH, MODELS_DIR, FIGURES_DIR, RANDOM_STATE, signed_log_array

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("talk", font_scale=0.82)
REPORTS_DIR = BASE_DIR / "reports"


def get_feature_columns(df: pd.DataFrame) -> list:
    # استبعاد الأعمدة غير الرقمية والهدف وأعمدة K-Means لمنع أي تسريب بيانات
    drop_cols = {
        "company_name",
        "fyear",
        "status_label",
        "target",
        "Division",
        "risk_profile_name",
        "risk_cluster",
        "dist_to_distress_center",
    }
    num_cols = [
        c for c in df.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    return num_cols


def make_scaled_prep() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(signed_log_array, feature_names_out="one-to-one")),
        ("scaler", RobustScaler()),
    ])


def make_tree_prep() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])


def build_model_candidates(y_train: np.ndarray):
    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    return {
        "Logistic Regression": Pipeline([
            ("prep", make_scaled_prep()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "KNN": Pipeline([
            ("prep", make_scaled_prep()),
            ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)),
        ]),
        "SVM (RBF)": Pipeline([
            ("prep", make_scaled_prep()),
            ("clf", SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
        ]),
        "Random Forest": Pipeline([
            ("prep", make_tree_prep()),
            ("clf", RandomForestClassifier(
                n_estimators=200, max_depth=14, min_samples_leaf=5,
                class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("prep", make_tree_prep()),
            ("clf", HistGradientBoostingClassifier(
                max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                class_weight="balanced", random_state=RANDOM_STATE
            )),
        ]),
        "XGBoost": Pipeline([
            ("prep", make_tree_prep()),
            ("clf", XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                n_jobs=-1, random_state=RANDOM_STATE
            )),
        ]),
    }


def precision_at_top_k(y_true: np.ndarray, scores: np.ndarray, top_frac: float) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    k = max(1, int(np.ceil(n * top_frac)))
    top_idx = np.argsort(-scores)[:k]
    return float(np.mean(y_true[top_idx] == 1))


def train_and_evaluate(df: pd.DataFrame):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].copy()
    y = df["target"].astype(int).values
    groups = df["company_name"].values

    # تقسيم صارم حسب الشركة لمنع تسرب البيانات بين السنوات
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y[train_idx], y[test_idx]
    groups_train = groups[train_idx]

    # اختيار أفضل نموذج وتوليد تنبؤات OOF عبر StratifiedGroupKFold على التدريب فقط
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rng = np.random.RandomState(RANDOM_STATE)
    max_cv_distance_samples = min(15000, len(X_train))

    cv_scores = {}
    oof_predictions = {}
    model_names = list(build_model_candidates(y_train).keys())

    for name in model_names:
        fold_pr_aucs = []
        oof_scores = np.zeros(len(X_train), dtype=float)

        for tr_sub_idx, va_sub_idx in sgkf.split(X_train, y_train, groups=groups_train):
            X_tr_fold = X_train.iloc[tr_sub_idx]
            y_tr_fold = y_train[tr_sub_idx]
            X_va_fold = X_train.iloc[va_sub_idx]
            y_va_fold = y_train[va_sub_idx]

            if name in {"KNN", "SVM (RBF)"} and len(X_tr_fold) > max_cv_distance_samples:
                sub_pick = rng.choice(len(X_tr_fold), size=max_cv_distance_samples, replace=False)
                X_tr_fold = X_tr_fold.iloc[sub_pick]
                y_tr_fold = y_tr_fold[sub_pick]

            fold_pipe = build_model_candidates(y_tr_fold)[name]
            fold_pipe.fit(X_tr_fold, y_tr_fold)
            va_proba = fold_pipe.predict_proba(X_va_fold)[:, 1]
            oof_scores[va_sub_idx] = va_proba
            fold_pr_aucs.append(average_precision_score(y_va_fold, va_proba))

        cv_scores[name] = float(np.mean(fold_pr_aucs))
        oof_predictions[name] = oof_scores

    best_model_name = max(cv_scores, key=cv_scores.get)
    all_risk_tiers = {
        n: {
            "top5_cutoff": float(np.percentile(o, 95.0)),
            "top20_cutoff": float(np.percentile(o, 80.0)),
        }
        for n, o in oof_predictions.items()
    }
    best_tiers = all_risk_tiers[best_model_name]
    tier_top20_cutoff = best_tiers["top20_cutoff"]
    tier_top5_cutoff = best_tiers["top5_cutoff"]

    # التدريب النهائي على كامل Train Set والتقييم مرة واحدة على Test Set المستقلة
    max_distance_samples = min(20000, len(X_train))
    dist_idx = rng.choice(len(X_train), size=max_distance_samples, replace=False)

    final_candidates = build_model_candidates(y_train)
    rows = []
    curves = {}
    fitted_pipelines = {}

    for name, pipe in final_candidates.items():
        if name in {"KNN", "SVM (RBF)"}:
            x_tr, y_tr = X_train.iloc[dist_idx], y_train[dist_idx]
        else:
            x_tr, y_tr = X_train, y_train

        pipe.fit(x_tr, y_tr)
        fitted_pipelines[name] = pipe

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred_top20 = (y_proba >= tier_top20_cutoff).astype(int)

        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        p_at_5 = precision_at_top_k(y_test, y_proba, 0.05)
        p_at_20 = precision_at_top_k(y_test, y_proba, 0.20)

        rows.append({
            "Model": name,
            "CV_PR_AUC": round(cv_scores[name], 4),
            "Test_ROC_AUC": round(roc_auc, 4),
            "Test_PR_AUC": round(pr_auc, 4),
            "Precision_at_5pct": round(p_at_5, 4),
            "Precision_at_20pct": round(p_at_20, 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_proba)
        curves[name] = (fpr, tpr, r_curve, p_curve, y_pred_top20)

    metrics_df = pd.DataFrame(rows).sort_values("CV_PR_AUC", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(REPORTS_DIR / "models_comparison_metrics.csv", index=False)

    best_pipe = fitted_pipelines[best_model_name]

    report_lines = [
        "=== MODELS COMPARISON REPORT (GROUP SPLIT + STRATIFIEDGROUPKFOLD SELECTION) ===",
        f"Train Records: {len(X_train):,} | Test Records: {len(X_test):,}",
        f"Total Features Used: {len(feature_cols)}",
        f"Best Model Selected via 5-Fold StratifiedGroupKFold (CV PR-AUC): {best_model_name} ({cv_scores[best_model_name]:.4f})",
        f"OOF Risk Tiers (Best Model): Top 20% Cutoff = {tier_top20_cutoff:.4f} | Top 5% Cutoff = {tier_top5_cutoff:.4f}",
        "",
        "--- Evaluation Metrics Table ---",
        metrics_df.to_string(index=False),
        "",
        "--- Generated Figures ---",
        "1. reports/figures/04_models_roc_and_pr.png",
        "2. reports/figures/05_models_metrics_and_cm.png",
    ]
    (REPORTS_DIR / "models_comparison_report.txt").write_text("\n".join(report_lines), encoding="utf-8")

    # --- رسمة 04: ROC & Precision-Recall Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    for name, (fpr, tpr, r_curve, p_curve, _) in curves.items():
        roc_val = metrics_df.loc[metrics_df["Model"] == name, "Test_ROC_AUC"].values[0]
        pr_val = metrics_df.loc[metrics_df["Model"] == name, "Test_PR_AUC"].values[0]
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_val:.3f})")
        axes[1].plot(r_curve, p_curve, linewidth=2, label=f"{name} (AP={pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves Comparison (Held-Out Test Set)", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("Precision-Recall Curves Comparison (Held-Out Test Set)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_models_roc_and_pr.png", dpi=300)
    plt.close()

    # --- رسمة 05: Metrics Bar Chart & Best Model Confusion Matrix at Top-20% OOF Cutoff ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["Test_ROC_AUC", "Test_PR_AUC", "Precision_at_5pct", "Precision_at_20pct"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=axes[0])
    axes[0].set_title("Model Performance Across Key Metrics (Test Set)", fontweight="bold")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(loc="upper right", fontsize=8.5)

    best_y_pred = curves[best_model_name][4]
    cm = confusion_matrix(y_test, best_y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Below Top-20% (0)", "Top-20% Risk (1)"],
        yticklabels=["Alive (0)", "Failed (1)"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix @ Top-20% Cutoff ({tier_top20_cutoff:.3f}) — {best_model_name}", fontweight="bold")
    axes[1].set_xlabel("Predicted Tier")
    axes[1].set_ylabel("Actual Label")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "05_models_metrics_and_cm.png", dpi=300)
    plt.close()

    joblib.dump(
        {
            "best_model_name": best_model_name,
            "pipeline": best_pipe,
            "all_pipelines": fitted_pipelines,
            "feature_cols": feature_cols,
            "metrics_df": metrics_df,
            "risk_tiers": best_tiers,
            "all_risk_tiers": all_risk_tiers,
        },
        MODELS_DIR / "best_failure_model.joblib",
    )

    print(f"Training completed. Best model (CV PR-AUC): {best_model_name}. Reports & figures saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    df_proc = pd.read_csv(PROCESSED_DATA_PATH)
    train_and_evaluate(df_proc)