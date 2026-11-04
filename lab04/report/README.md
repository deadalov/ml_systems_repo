# Lab 4: Reproducible, Leakage-Free Data Pipeline & Data Card (UCI Adult)

## 1. One-Command Reproducibility
Run from the repository root: `python lab04/src/lab04_pipeline.py`

## 2. Leakage-Free Architecture & Validation Summary
* **Split Before Cleaning:** 80/20 stratified train/test split performed prior to deduplication, imputation, outlier clipping, and scaling.
* **Outlier Clipping & Imputation:** Median/mode imputation and 1%-99% quantile clipping fitted strictly on `X_train`.
* **Feature Engineering:** Stateless transformations (`net_capital`, `has_capital_activity`, `hours_per_age_ratio`).
* **Label-Quality Audit:** Verified binary target (`<=50K` vs `>50K`) with 0 corrupted labels.

## 3. Data Card (UCI Adult OpenML v2)
* **Source:** 1994 U.S. Census Bureau database (48,842 rows, 14 features).
* **Missing Values:** Present in `workclass`, `occupation`, and `native-country`.
* **Integrity:** Deterministic split (`random_state=42`) verified with SHA256 hashes in `lab04/results/validation_report.json`.
