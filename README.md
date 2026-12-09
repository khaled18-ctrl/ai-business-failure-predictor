# AI Business Failure Predictor & Recovery Simulator

End-to-end corporate financial distress prediction, K-Means risk segmentation, Explainable AI (XAI), and interactive recovery simulation system (1999-2018).

## Step 1: EDA & Feature Engineering (src/02_eda.py)
- Cleans data, engineers financial ratios and YoY features.
![EDA Overview](reports/figures/01_eda_overview.png)
![EDA Distributions](reports/figures/02_eda_distributions_and_corr.png)

## Step 2: K-Means Risk Clusters (src/03_kmeans.py)
- Segments companies into risk clusters (C0 to C3) using signed log scaling and RobustScaler.
![K-Means Clusters](reports/figures/03_kmeans_clusters.png)

## Step 3: Models Benchmark (src/04_train_models.py)
- Trains Logistic Regression, KNN, SVM, Random Forest, HistGradientBoosting, and XGBoost with GroupShuffleSplit.
![ROC and PR Curves](reports/figures/04_models_roc_and_pr.png)
![Metrics and Confusion Matrix](reports/figures/05_models_metrics_and_cm.png)

## Step 4: XAI and Recovery Simulator (src/05_xai_and_simulator.py)
- Ranks top risk drivers and simulates recovery scenarios.
![Top Risk Drivers](reports/figures/06_xai_top_drivers.png)
![Recovery Simulator Demo](reports/figures/07_recovery_simulator_demo.png)

## Step 5: Dashboard (app/dashboard.py)
- Run locally with: streamlit run app/dashboard.py
