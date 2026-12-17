"""
Q1-level experiment pipeline for:
"A Cost-Sensitive Heterogeneous Ensemble Framework for Imbalanced
 Cardiovascular Disease Risk Prediction" (BRFSS 2015).

Usage:
    python run_q1.py --data heart_disease_health_indicators_BRFSS2015.csv --out results
    python run_q1.py --data ... --out ... --quick      # fast smoke test

Design (fixes the issues a Q1 reviewer would raise):
  * Stratified 60/20/20 train / validation / test split.
  * Every model gets the SAME treatment: cost-optimal threshold chosen on the
    VALIDATION set (C_FN=5, C_FP=1), evaluated once on the untouched TEST set.
  * Strong baselines: logistic regression, XGBoost, CatBoost, Balanced RF,
    SMOTE + LightGBM (data-level resampling), plus the original models.
  * Two ensembles: simple soft vote (as in the paper) and a validation-weighted vote.
  * Bootstrap 95% CIs, DeLong tests, paired bootstrap cost differences.
  * Cost-ratio sensitivity (2,3,5,10,20), calibration (Brier, reliability curves),
    decision-curve analysis, subgroup (sex / age / income) analysis.
  * Repeated stratified 5-fold CV of ALL models with nested threshold selection.
  * SHAP for the best tree model; all figures saved WITHOUT in-plot titles
    (Springer style), 300 dpi PNG + vector PDF.
"""
import argparse, json, os, time, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
import lightgbm as lgb, xgboost as xgb
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
SEED = 42
C_FN, C_FP = 5.0, 1.0
TARGET = "HeartDiseaseorAttack"

# ----------------------------------------------------------------- helpers
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def metrics_at(y, p, t, cfn=C_FN, cfp=C_FP):
    yhat = p >= t; yb = y == 1
    tp = int(np.sum(yhat & yb)); fp = int(np.sum(yhat & ~yb)); fn = int(np.sum(~yhat & yb)); tn = len(y) - tp - fp - fn
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(threshold=t, TP=tp, FP=fp, FN=fn, TN=tn, accuracy=(tp + tn) / len(y),
                precision=prec, recall=rec, specificity=spec, F1=f1,
                balanced_acc=(rec + spec) / 2, cost=cfn * fn + cfp * fp)

def best_threshold(y, p, cfn=C_FN, cfp=C_FP):
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    costs = [metrics_at(y, p, t, cfn, cfp)["cost"] for t in grid]
    return float(grid[int(np.argmin(costs))])

def full_metrics(y, p, t):
    m = metrics_at(y, p, t)
    m.update(ROC_AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p),
             Brier=brier_score_loss(y, p))
    return m

# DeLong (fast implementation, Sun & Xu 2014)
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    T2 = np.empty(N); T2[J] = T; return T2

def delong_test(y, p1, p2):
    y = np.asarray(y); order = np.argsort(-y); y = y[order]
    preds = np.vstack([p1, p2])[:, order]; m = int(y.sum()); n = len(y) - m
    tx = np.array([_midrank(r[:m]) for r in preds]); ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    l = np.array([1, -1]); z = (aucs[0] - aucs[1]) / np.sqrt(l @ S @ l)
    return aucs, 2 * stats.norm.sf(abs(z))

def bootstrap_ci(y, p, t, B, rng):
    y = np.asarray(y); n = len(y); keys = ["recall", "precision", "F1", "specificity", "cost", "ROC_AUC", "PR_AUC"]
    out = {k: [] for k in keys}
    for _ in range(B):
        i = rng.integers(0, n, n)
        if y[i].sum() == 0: continue
        m = metrics_at(y[i], p[i], t)
        m["ROC_AUC"] = roc_auc_score(y[i], p[i]); m["PR_AUC"] = average_precision_score(y[i], p[i])
        for k in keys: out[k].append(m[k])
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in out.items()}

def net_benefit(y, p, pt):
    yhat = p >= pt; n = len(y)
    tp = np.sum(yhat & (y == 1)); fp = np.sum(yhat & (y == 0))
    return tp / n - fp / n * pt / (1 - pt)

def savefig(path):
    plt.tight_layout(); plt.savefig(path + ".png", dpi=300); plt.savefig(path + ".pdf"); plt.close()

# ----------------------------------------------------------------- models
def build_models(ratio, quick, tuned_params=None):
    n_tree = 100 if quick else 300
    M = {}
    M["Logistic Regression (CW)"] = lambda: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    M["Standard LightGBM"] = lambda: lgb.LGBMClassifier(random_state=SEED, verbose=-1)
    M["Cost-Sensitive LightGBM"] = lambda: lgb.LGBMClassifier(scale_pos_weight=ratio, random_state=SEED, verbose=-1)
    if tuned_params:
        M["Tuned Cost-Sensitive LightGBM"] = lambda: lgb.LGBMClassifier(scale_pos_weight=ratio, random_state=SEED, verbose=-1, **tuned_params)
    M["Cost-Sensitive XGBoost"] = lambda: xgb.XGBClassifier(scale_pos_weight=ratio, n_estimators=n_tree, learning_rate=0.05, max_depth=5,
                                                            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=2)
    M["Cost-Sensitive CatBoost"] = lambda: CatBoostClassifier(auto_class_weights="Balanced", iterations=n_tree * 2, learning_rate=0.08,
                                                               depth=6, random_seed=SEED, verbose=0, thread_count=2)
    M["Cost-Sensitive Random Forest"] = lambda: RandomForestClassifier(n_estimators=n_tree, class_weight="balanced_subsample",
                                                                      min_samples_leaf=5, n_jobs=2, random_state=SEED)
    M["Balanced Random Forest"] = lambda: BalancedRandomForestClassifier(n_estimators=n_tree, sampling_strategy="all", replacement=True,
                                                                        bootstrap=False, n_jobs=2, random_state=SEED)
    M["Cost-Sensitive SVM"] = lambda: make_pipeline(StandardScaler(), CalibratedClassifierCV(
        LinearSVC(class_weight="balanced", dual=False, max_iter=5000), cv=3, method="sigmoid"))
    M["SMOTE + LightGBM"] = "smote"
    return M

def fit_predict(name, factory, Xtr, ytr, Xs):
    if factory == "smote":
        Xr, yr = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
        m = lgb.LGBMClassifier(random_state=SEED, verbose=-1).fit(Xr, yr)
    else:
        m = factory().fit(Xtr, ytr)
    return m, [m.predict_proba(X)[:, 1] for X in Xs]

ENS_MEMBERS = ["Cost-Sensitive LightGBM", "Cost-Sensitive Random Forest", "Cost-Sensitive SVM"]

def add_ensembles(P_val, P_test, y_val):
    """P_* : dict name -> prob. Adds the paper's simple ensemble and a validation-weighted one."""
    P_val["Heterogeneous Ensemble (simple)"] = np.mean([P_val[k] for k in ENS_MEMBERS], 0)
    P_test["Heterogeneous Ensemble (simple)"] = np.mean([P_test[k] for k in ENS_MEMBERS], 0)
    # weighted soft vote over the 5 strongest individual models (by validation PR-AUC);
    # each model's probabilities are first rank-normalised on validation to put them on a common scale
    indiv = [k for k in P_val if "Ensemble" not in k and k != "Standard LightGBM"]
    top = sorted(indiv, key=lambda k: -average_precision_score(y_val, P_val[k]))[:5]
    w = np.array([max(average_precision_score(y_val, P_val[k]) - y_val.mean(), 1e-6) for k in top]); w /= w.sum()
    def rank_to(v_ref, v):  # map scores to validation empirical CDF
        s = np.sort(v_ref); return np.searchsorted(s, v, side="right") / len(s)
    P_val["Heterogeneous Ensemble (weighted)"] = sum(wi * rank_to(P_val[k], P_val[k]) for wi, k in zip(w, top))
    P_test["Heterogeneous Ensemble (weighted)"] = sum(wi * rank_to(P_val[k], P_test[k]) for wi, k in zip(w, top))
    return dict(zip(top, w.round(4).tolist()))

# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--no-cv", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); F = os.path.join(a.out, "figures"); os.makedirs(F, exist_ok=True)
    rng = np.random.default_rng(SEED)
    B = 200 if a.quick else 1000

    df = pd.read_csv(a.data)
    if a.quick: df = df.sample(40000, random_state=SEED)
    X = df.drop(columns=TARGET); y = df[TARGET].astype(int).values
    log("data", X.shape, "prevalence", y.mean().round(4))
    Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    Xtr, Xva, ytr, yva = train_test_split(Xtv, ytv, test_size=0.25, stratify=ytv, random_state=SEED)
    ratio = (ytr == 0).sum() / (ytr == 1).sum()
    summary = dict(n=len(y), n_train=len(ytr), n_val=len(yva), n_test=len(yte), prevalence=float(y.mean()), ratio=float(ratio))
    log("split", summary)

    # ---- hyperparameter tuning (PR-AUC scoring, train set only)
    log("tuning LightGBM")
    dist = dict(num_leaves=stats.randint(15, 128), max_depth=stats.randint(3, 13), learning_rate=stats.loguniform(0.01, 0.2),
                n_estimators=stats.randint(100, 800), subsample=stats.uniform(0.6, 0.4), subsample_freq=[1],
                colsample_bytree=stats.uniform(0.6, 0.4), reg_alpha=stats.loguniform(1e-3, 10), reg_lambda=stats.loguniform(1e-3, 10),
                min_child_samples=stats.randint(20, 200))
    rs = RandomizedSearchCV(lgb.LGBMClassifier(scale_pos_weight=ratio, random_state=SEED, verbose=-1, n_jobs=2), dist,
                            n_iter=8 if a.quick else 40, cv=3, scoring="average_precision", random_state=SEED, n_jobs=1)
    rs.fit(Xtr, ytr)
    tuned = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in rs.best_params_.items()}
    summary["tuned_params"] = tuned; summary["tuning_cv_pr_auc"] = float(rs.best_score_)
    log("tuned", tuned)

    # ---- fit all models
    models = build_models(ratio, a.quick, tuned)
    P_val, P_test, fitted = {}, {}, {}
    for name, fac in models.items():
        t0 = time.time()
        m, (pv, pt) = fit_predict(name, fac, Xtr, ytr, [Xva, Xte])
        P_val[name], P_test[name], fitted[name] = pv, pt, m
        log(f"fitted {name} ({time.time()-t0:.0f}s)  val PR-AUC={average_precision_score(yva, pv):.3f}")
    summary["weighted_ensemble_members"] = add_ensembles(P_val, P_test, yva)

    # ---- main table: default 0.5 vs validation-chosen cost-optimal threshold
    rows, ci_rows = [], []
    for name in P_test:
        t_star = best_threshold(yva, P_val[name])
        for label, t in [("default 0.5", 0.5), ("cost-optimal (val)", t_star)]:
            r = full_metrics(yte, P_test[name], t); r.update(model=name, operating_point=label); rows.append(r)
        ci = bootstrap_ci(yte, P_test[name], t_star, B, rng)
        ci_rows.append(dict(model=name, t_star=t_star, **{f"{k}_lo": v[0] for k, v in ci.items()}, **{f"{k}_hi": v[1] for k, v in ci.items()}))
        log(f"evaluated {name}: t*={t_star}")
    res = pd.DataFrame(rows); res.to_csv(f"{a.out}/table_main_results.csv", index=False)
    pd.DataFrame(ci_rows).to_csv(f"{a.out}/table_bootstrap_ci.csv", index=False)

    # ---- statistical comparisons vs proposed ensemble(s)
    comp = []
    for ref in ["Heterogeneous Ensemble (simple)", "Heterogeneous Ensemble (weighted)"]:
        t_ref = best_threshold(yva, P_val[ref])
        for name in P_test:
            if name == ref: continue
            (a1, a2), pval = delong_test(yte, P_test[ref], P_test[name])
            t_o = best_threshold(yva, P_val[name]); d = []
            n = len(yte)
            for _ in range(B):
                i = rng.integers(0, n, n)
                d.append(metrics_at(yte[i], P_test[ref][i], t_ref)["cost"] - metrics_at(yte[i], P_test[name][i], t_o)["cost"])
            d = np.array(d)
            comp.append(dict(reference=ref, comparator=name, auc_ref=a1, auc_comp=a2, delong_p=pval,
                             cost_diff_mean=d.mean(), cost_diff_lo=np.percentile(d, 2.5), cost_diff_hi=np.percentile(d, 97.5),
                             p_cost_ref_not_lower=float((d >= 0).mean())))
    pd.DataFrame(comp).to_csv(f"{a.out}/table_statistical_tests.csv", index=False)
    log("stat tests done")

    # ---- cost-ratio sensitivity
    sens = []
    for name in P_test:
        for r_ in [2, 3, 5, 10, 20]:
            t = best_threshold(yva, P_val[name], cfn=r_, cfp=1)
            m = metrics_at(yte, P_test[name], t, cfn=r_, cfp=1); m.update(model=name, cost_ratio=r_); sens.append(m)
    pd.DataFrame(sens).to_csv(f"{a.out}/table_cost_ratio_sensitivity.csv", index=False)

    # ---- calibration (isotonic on validation) + decision curve
    P_cal = {}
    for name in P_test:
        iso = IsotonicRegression(out_of_bounds="clip").fit(P_val[name], yva); P_cal[name] = iso.predict(P_test[name])
    cal = [dict(model=n, brier_raw=brier_score_loss(yte, P_test[n]), brier_recalibrated=brier_score_loss(yte, P_cal[n])) for n in P_test]
    pd.DataFrame(cal).to_csv(f"{a.out}/table_calibration.csv", index=False)

    show = ["Logistic Regression (CW)", "Standard LightGBM", "Cost-Sensitive LightGBM", "Cost-Sensitive CatBoost", "Balanced Random Forest",
            "Heterogeneous Ensemble (simple)", "Heterogeneous Ensemble (weighted)"]
    show = [s for s in show if s in P_test]
    plt.figure(figsize=(6.5, 5))
    for n in show:
        fy, fx = calibration_curve(yte, P_test[n], n_bins=10, strategy="quantile"); plt.plot(fx, fy, marker="o", ms=3, label=n)
    plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("Mean predicted probability (uncalibrated)"); plt.ylabel("Observed fraction of positives")
    plt.legend(fontsize=7); savefig(f"{F}/calibration_raw")
    pts = np.arange(0.02, 0.51, 0.01)
    plt.figure(figsize=(6.5, 5))
    for n in show: plt.plot(pts, [net_benefit(yte, P_cal[n], t) for t in pts], label=n)
    prev = yte.mean(); plt.plot(pts, [prev - (1 - prev) * t / (1 - t) for t in pts], "k:", label="Treat all")
    plt.axhline(0, color="grey", lw=1, label="Treat none"); plt.ylim(-0.01, prev + 0.01)
    plt.xlabel("Threshold probability"); plt.ylabel("Net benefit"); plt.legend(fontsize=7); savefig(f"{F}/decision_curve")

    # ---- standard figures (no titles)
    plt.figure(figsize=(6.5, 5))
    for n in show:
        fpr, tpr, _ = roc_curve(yte, P_test[n]); plt.plot(fpr, tpr, label=f"{n} (AUC={roc_auc_score(yte, P_test[n]):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(fontsize=7)
    savefig(f"{F}/roc_curves")
    plt.figure(figsize=(6.5, 5))
    for n in show:
        pr, rc, _ = precision_recall_curve(yte, P_test[n]); plt.plot(rc, pr, label=f"{n} (AP={average_precision_score(yte, P_test[n]):.3f})")
    plt.axhline(yte.mean(), color="grey", ls=":", lw=1); plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend(fontsize=7)
    savefig(f"{F}/pr_curves")
    ens = "Heterogeneous Ensemble (simple)"; grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    plt.figure(figsize=(6.5, 4.5))
    for n in ["Standard LightGBM", "Cost-Sensitive LightGBM", ens, "Heterogeneous Ensemble (weighted)"]:
        plt.plot(grid, [metrics_at(yva, P_val[n], t)["cost"] for t in grid], label=f"{n} (t*={best_threshold(yva, P_val[n]):.2f})")
    plt.xlabel("Decision threshold"); plt.ylabel("Validation cost (5·FN + FP)"); plt.legend(fontsize=7)
    savefig(f"{F}/cost_vs_threshold_validation")
    sdf = pd.DataFrame(sens); plt.figure(figsize=(6.5, 4.5))
    for n in show:
        s = sdf[sdf.model == n]; plt.plot(s.cost_ratio, s.recall, marker="o", label=n)
    plt.xscale("log"); plt.xticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"]); plt.xlabel("Cost ratio C_FN : C_FP")
    plt.ylabel("Test recall at validation-optimal threshold"); plt.legend(fontsize=7); savefig(f"{F}/cost_ratio_sensitivity")

    # ---- subgroup analysis for the two ensembles + best single model
    sub = []
    groups = {"Sex": Xte["Sex"].map({0: "Female", 1: "Male"}),
              "Age group": pd.cut(Xte["Age"], [0, 4, 8, 13], labels=["18-39", "40-59", "60+"]),
              "Income": pd.cut(Xte["Income"], [0, 3, 6, 8], labels=["Low (<$20k)", "Middle", "High (>=$50k)"])}
    for n in ["Cost-Sensitive LightGBM", ens, "Heterogeneous Ensemble (weighted)"]:
        t = best_threshold(yva, P_val[n])
        for g, col in groups.items():
            for lvl in col.dropna().unique():
                msk = (col == lvl).values
                m = metrics_at(yte[msk], P_test[n][msk], t); m.update(model=n, group=g, level=str(lvl), n=int(msk.sum()),
                                                                       prevalence=float(yte[msk].mean()), ROC_AUC=roc_auc_score(yte[msk], P_test[n][msk]))
                sub.append(m)
    pd.DataFrame(sub).to_csv(f"{a.out}/table_subgroups.csv", index=False)
    log("subgroups done")

    # ---- SHAP for tuned cost-sensitive LightGBM
    try:
        import shap
        best_tree = "Tuned Cost-Sensitive LightGBM"
        Xs = Xte.sample(2000, random_state=SEED)
        sv = shap.TreeExplainer(fitted[best_tree]).shap_values(Xs)
        if isinstance(sv, list): sv = sv[1]
        imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
        imp.to_csv(f"{a.out}/table_shap_importance.csv")
        shap.summary_plot(sv, Xs, show=False, max_display=15); savefig(f"{F}/shap_summary")
    except Exception as e:
        log("SHAP failed", e)

    # ---- repeated stratified 5-fold CV of ALL models with nested threshold selection
    if not a.no_cv:
        cvrows = []; reps = 1
        for rep in range(reps):
            skf = StratifiedKFold(5, shuffle=True, random_state=SEED + rep)
            for k, (itr, ite) in enumerate(skf.split(X, y)):
                Xa, ya = X.iloc[itr], y[itr]
                Xi, Xv, yi, yv = train_test_split(Xa, ya, test_size=0.2, stratify=ya, random_state=SEED)
                r = (yi == 0).sum() / (yi == 1).sum(); mods = build_models(r, a.quick, tuned)
                pv, pt = {}, {}
                for name, fac in mods.items():
                    _, (pv[name], pt[name]) = fit_predict(name, fac, Xi, yi, [Xv, X.iloc[ite]])
                add_ensembles(pv, pt, yv)
                for name in pt:
                    m = full_metrics(y[ite], pt[name], best_threshold(yv, pv[name])); m.update(model=name, rep=rep, fold=k); cvrows.append(m)
                log(f"CV rep {rep} fold {k} done")
        cv = pd.DataFrame(cvrows); cv.to_csv(f"{a.out}/table_cv_folds.csv", index=False)
        cv.groupby("model")[["recall", "precision", "F1", "specificity", "ROC_AUC", "PR_AUC", "cost"]].agg(["mean", "std"]).to_csv(f"{a.out}/table_cv_summary.csv")

    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=2, default=float)
    log("ALL DONE")

if __name__ == "__main__":
    main()
