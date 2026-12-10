# AI Business Failure Predictor & Sensitivity Simulator

End-to-end corporate financial distress modeling (1999–2018), unsupervised group discovery, held-out evaluation, explainable AI (XAI), and parameter sensitivity simulation.

## Methodology & Key Guardrails
- **Target Definition:** `target = 1` only in the last two recorded fiscal years (`fyear`) for companies with `status_label == "failed"`, and `0` otherwise.
- **Unit Repair & Neutral Experimental Ratios:** Repairs `1/1000`-scaled cells (`repair_units`), drops exact duplicate `X17` when equal to `X14`, and builds neutral experimental ratios (`ratio_1` .. `ratio_5`) alongside YoY changes and `negative_metrics_count`.
- **Leakage Prevention:** Group-based train/test split (`GroupShuffleSplit` by `company_name`), `StratifiedGroupKFold(shuffle=True)` on training data for model selection (`CV PR-AUC`) and OOF risk tiers, and explicit exclusion of K-Means columns (`risk_cluster`, `dist_to_distress_center`) from supervised features.

## Pipeline Execution Order
1. **EDA & Feature Engineering (`src/02_eda.py`)** *(note: `01` is not a separate script in this repo; `02_eda.py` is the first pipeline stage)*
   ![EDA Overview](reports/figures/01_eda_overview.png)
   ![EDA Distributions](reports/figures/02_eda_distributions_and_corr.png)
2. **Unsupervised Group Discovery (`src/03_kmeans.py`)**
   ![K-Means Clusters](reports/figures/03_kmeans_clusters.png)
3. **Models Benchmark (`src/04_train_models.py`)**
   - Compares Logistic Regression, KNN, SVM (RBF), Random Forest, HistGradientBoosting, and XGBoost on `CV PR-AUC`, `Test ROC-AUC`, `Test PR-AUC`, `Precision@5%`, and `Precision@20%`.
   ![ROC and PR Curves](reports/figures/04_models_roc_and_pr.png)
   ![Metrics and Confusion Matrix](reports/figures/05_models_metrics_and_cm.png)
4. **XAI & Sensitivity Simulator (`src/05_xai_and_simulator.py`)**
   - Computes held-out test permutation importance and runs illustrative sensitivity shifts (`shift_feature` with updated YoY and negative counts).
   ![Top Risk Drivers](reports/figures/06_xai_top_drivers.png)
   ![Sensitivity Simulator Demo](reports/figures/07_recovery_simulator_demo.png)
5. **Interactive Dashboard (`app/dashboard.py`)**
   - Run locally with: `streamlit run app/dashboard.py`

## Limitations & Scope
- Experimental ratios (`ratio_1`..`ratio_5`) are numerical combinations without guaranteed accounting-standard equivalence.
- Model scores reflect class weighting and should be interpreted via ranking metrics (`PR-AUC`, `Precision@5%`, `Precision@20%`) and OOF tiers rather than raw calibrated probabilities at `0.50`.
- Sensitivity shifts test how model risk scores respond to controlled parameter changes and do not represent guaranteed real-world turnaround outcomes.