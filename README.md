# Decision-Threshold Selection vs. Class-Imbalance Correction in CVD Screening (BRFSS 2015) — Code and Results

Supplementary material for the paper *"Decision-threshold selection, not class-imbalance correction or ensembling, determines clinical utility in cardiovascular disease screening: a cost-sensitive benchmark of twelve learners on 253,680 BRFSS respondents"*.
This package holds the full code and every result table and figure reported in the paper. Every number can be regenerated from the code.

## Data

- **Source:** 2015 BRFSS Heart Disease Health Indicators dataset (Teboul, Kaggle: `alexteboul/heart-disease-health-indicators-dataset`), derived from the CDC Behavioral Risk Factor Surveillance System 2015.
- **File:** `heart_disease_health_indicators_BRFSS2015.csv`. It has 253,680 rows, 21 predictors and the target `HeartDiseaseorAttack`; prevalence is 9.42%.
- **MD5** of the file used: `1044a4d01830fd9df016eb0d68f627b1`.
- The data are public and de-identified. They are not redistributed here; attach the Kaggle dataset instead.

## Contents

```
code/
  run_q1.py                               full experiment pipeline (command line)
  make_paper_figures.py                   extra paper figures (convergence, forest plot, subgroups, correlation)
  study_design_diagram.mmd                Mermaid source of the study-design figure
  cvd_cost_sensitive_ensemble.ipynb       pipeline + extra figures as a Kaggle notebook
results/
  summary.json                            split sizes, class ratio, tuned hyperparameters
  table_main_results.csv                  test-set metrics for every model at the default 0.5 threshold and at the validation-selected cost-optimal threshold
  table_bootstrap_ci.csv                  95% bootstrap confidence intervals (1,000 resamples) at the cost-optimal threshold
  table_statistical_tests.csv             DeLong tests (ROC-AUC) and paired-bootstrap cost differences vs. both ensembles
  table_cost_ratio_sensitivity.csv        results for C_FN:C_FP = 2, 3, 5, 10, 20
  table_calibration.csv                   Brier score before and after isotonic recalibration
  table_subgroups.csv                     performance by sex, age group and income group
  table_cv_folds.csv / table_cv_summary.csv   stratified 5-fold cross-validation of all models (nested threshold selection)
  table_shap_importance.csv               mean |SHAP| per feature (tuned cost-sensitive LightGBM)
  figures/                                ROC, PR, calibration, decision curve, cost vs. threshold, cost-ratio sensitivity, SHAP (PNG 300 dpi + PDF)
requirements.txt                          exact package versions used
```

## How to reproduce

```bash
pip install -r requirements.txt
python code/run_q1.py --data heart_disease_health_indicators_BRFSS2015.csv --out results
python code/make_paper_figures.py results results/figures heart_disease_health_indicators_BRFSS2015.csv
```

On Kaggle, open `cvd_cost_sensitive_ensemble.ipynb`, add the dataset as input, and choose *Run All*. A 2-core CPU run takes about 20 minutes. All random seeds are fixed at 42. The results were produced with Python 3.13 and the package versions in `requirements.txt`.

## Protocol

1. **Data split.** Stratified 60/20/20 split into training (152,208 rows), validation (50,736) and test (50,736) sets.
2. **Models.**
   - Logistic regression (class-weighted)
   - Standard LightGBM
   - Cost-sensitive LightGBM (`scale_pos_weight` = 9.62)
   - Tuned cost-sensitive LightGBM (RandomizedSearchCV, 40 candidates, 3-fold, scored on PR-AUC, training set only)
   - Cost-sensitive XGBoost
   - Cost-sensitive CatBoost
   - Cost-sensitive Random Forest (`balanced_subsample`)
   - Balanced Random Forest
   - Calibrated class-weighted linear SVM
   - SMOTE + LightGBM
   - The heterogeneous soft-voting ensemble (LightGBM + Random Forest + SVM)
   - A validation-weighted ensemble of the five strongest models
3. **Threshold selection.** For every model, the decision threshold that minimises the cost 5·FN + 1·FP is chosen on the **validation** set (grid 0.01–0.99). It is then applied once to the untouched **test** set.
4. **Uncertainty and comparisons.** Bootstrap 95% confidence intervals, DeLong tests and paired-bootstrap cost differences.
5. **Clinical analyses.** Sensitivity to the cost ratio, calibration and decision-curve analysis (after isotonic recalibration on validation), and subgroup analysis.
6. **Cross-validation.** Stratified 5-fold cross-validation of all models. Inside each fold, 20% of the training data is held out to select the threshold.

## Main results (test set, cost-optimal threshold)

| Model | t* | Recall | Precision | F1 | ROC-AUC | PR-AUC | Cost |
|---|---|---|---|---|---|---|---|
| Heterogeneous Ensemble (simple) | 0.41 | 0.681 | 0.296 | 0.413 | 0.850 | 0.368 | 15,347 |
| Heterogeneous Ensemble (weighted) | 0.79 | 0.671 | 0.303 | 0.418 | 0.850 | 0.371 | 15,234 |
| Tuned Cost-Sensitive LightGBM | 0.66 | 0.658 | 0.308 | 0.419 | 0.851 | 0.373 | 15,241 |
| Cost-Sensitive XGBoost | 0.65 | 0.661 | 0.308 | 0.420 | 0.850 | 0.371 | 15,216 |
| Standard LightGBM | 0.17 | 0.645 | 0.313 | 0.422 | 0.849 | 0.371 | 15,233 |
| Logistic Regression (CW) | 0.64 | 0.643 | 0.307 | 0.416 | 0.847 | 0.363 | 15,458 |
| SMOTE + LightGBM | 0.18 | 0.660 | 0.297 | 0.410 | 0.846 | 0.362 | 15,596 |
| Balanced Random Forest | 0.56 | 0.630 | 0.295 | 0.402 | 0.839 | 0.335 | 16,034 |

**Key finding.** Once each model's threshold is chosen on a cost basis using validation data, the boosting models, the ensembles and even logistic regression all reach similar clinical cost and F1. The choice of decision threshold matters far more than class weighting, resampling or ensembling. The full table is in `results/table_main_results.csv`.

## License

Code: MIT. Results and figures: CC BY 4.0.
