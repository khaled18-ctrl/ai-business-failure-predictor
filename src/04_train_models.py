import warnings
warnings.filterwarnings("ignore")

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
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
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
)
from xgboost import XGBClassifier

from config import BASE_DIR, PROCESSED_DATA_PATH, MODELS_DIR, FIGURES_DIR, RANDOM_STATE

plt.style.use("seaborn-v0_8-whitegrid")
sns.set_context("talk", font_scale=0.82)
REPORTS_DIR = BASE_DIR / "reports"


def signed_log_array(arr):
    return np.sign(arr) * np.log1p(np.abs(arr))


def get_feature_columns(df: pd.DataFrame) -> list:
    drop_cols = {"company_name", "fyear", "status_label", "target", "Division", "risk_profile_name"}
    num_cols = [
        c for c in df.columns
        if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])
    ]
    return num_cols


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

    # معالجة مسبقة مشتركة للنماذج الحساسة للمقياس (KNN, SVM, Logistic)
    scaled_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(signed_log_array, feature_names_out="one-to-one")),
        ("scaler", RobustScaler()),
    ])

    tree_prep = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])

    pos_count = max(int((y_train == 1).sum()), 1)
    neg_count = max(int((y_train == 0).sum()), 1)
    scale_pos_weight = neg_count / pos_count

    # عينة تدريبية منظمة لـ SVM و KNN للحفاظ على زمن تدريب معقول على 78k صف
    rng = np.random.RandomState(RANDOM_STATE)
    max_distance_samples = min(20000, len(X_train))
    dist_idx = rng.choice(len(X_train), size=max_distance_samples, replace=False)

    models = {
        "Logistic Regression": (
            Pipeline([
                ("prep", scaled_prep),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            X_train, y_train,
        ),
        "KNN": (
            Pipeline([
                ("prep", scaled_prep),
                ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)),
            ]),
            X_train.iloc[dist_idx], y_train[dist_idx],
        ),
        "SVM (RBF)": (
            Pipeline([
                ("prep", scaled_prep),
                ("clf", SVC(C=1.0, kernel="rbf", class_weight="balanced", probability=True, random_state=RANDOM_STATE)),
            ]),
            X_train.iloc[dist_idx], y_train[dist_idx],
        ),
        "Random Forest": (
            Pipeline([
                ("prep", tree_prep),
                ("clf", RandomForestClassifier(
                    n_estimators=200, max_depth=14, min_samples_leaf=5,
                    class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE
                )),
            ]),
            X_train, y_train,
        ),
        "HistGradientBoosting": (
            Pipeline([
                ("prep", tree_prep),
                ("clf", HistGradientBoostingClassifier(
                    max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                    class_weight="balanced", random_state=RANDOM_STATE
                )),
            ]),
            X_train, y_train,
        ),
        "XGBoost": (
            Pipeline([
                ("prep", tree_prep),
                ("clf", XGBClassifier(
                    n_estimators=300, learning_rate=0.05, max_depth=6,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight, eval_metric="logloss",
                    n_jobs=-1, random_state=RANDOM_STATE
                )),
            ]),
            X_train, y_train,
        ),
    }

    rows = []
    curves = {}
    fitted_pipelines = {}

    for name, (pipe, x_tr, y_tr) in models.items():
        pipe.fit(x_tr, y_tr)
        fitted_pipelines[name] = pipe

        y_proba = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= 0.5).astype(int)

        roc_auc = roc_auc_score(y_test, y_proba)
        pr_auc = average_precision_score(y_test, y_proba)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)

        rows.append({
            "Model": name,
            "ROC_AUC": round(roc_auc, 4),
            "PR_AUC": round(pr_auc, 4),
            "F1_Score": round(f1, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
        })

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_proba)
        curves[name] = (fpr, tpr, r_curve, p_curve, y_pred)

    metrics_df = pd.DataFrame(rows).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(REPORTS_DIR / "models_comparison_metrics.csv", index=False)

    best_model_name = metrics_df.loc[0, "Model"]
    best_pipe = fitted_pipelines[best_model_name]

    report_lines = [
        "=== MODELS COMPARISON REPORT (GROUP SPLIT BY COMPANY) ===",
        f"Train Records: {len(X_train):,} | Test Records: {len(X_test):,}",
        f"Total Features Used: {len(feature_cols)}",
        f"Best Model by PR-AUC: {best_model_name}",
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
        roc_val = metrics_df.loc[metrics_df["Model"] == name, "ROC_AUC"].values[0]
        pr_val = metrics_df.loc[metrics_df["Model"] == name, "PR_AUC"].values[0]
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_val:.3f})")
        axes[1].plot(r_curve, p_curve, linewidth=2, label=f"{name} (AP={pr_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves Comparison", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("Precision-Recall Curves Comparison", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "04_models_roc_and_pr.png", dpi=300)
    plt.close()

    # --- رسمة 05: Metrics Bar Chart & Best Model Confusion Matrix ---
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))

    melted = metrics_df.melt(
        id_vars="Model",
        value_vars=["ROC_AUC", "PR_AUC", "F1_Score", "Recall"],
        var_name="Metric",
        value_name="Score",
    )
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=axes[0])
    axes[0].set_title("Model Performance Across Key Metrics", fontweight="bold")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(loc="upper right", fontsize=8.5)

    best_y_pred = curves[best_model_name][4]
    cm = confusion_matrix(y_test, best_y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["Alive (0)", "Failed (1)"],
        yticklabels=["Alive (0)", "Failed (1)"],
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix — {best_model_name}", fontweight="bold")
    axes[1].set_xlabel("Predicted Label")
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
        },
        MODELS_DIR / "best_failure_model.joblib",
    )

    print("Training completed. Reports & figures saved in:", REPORTS_DIR)


if __name__ == "__main__":
    df_proc = pd.read_csv(PROCESSED_DATA_PATH)
    train_and_evaluate(df_proc)
