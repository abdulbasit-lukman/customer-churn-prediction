"""Customer churn prediction on the IBM Telco Customer Churn dataset.

Compares four classifiers under one leakage-safe preprocessing pipeline
(median imputation + standardisation for numeric features, most-frequent
imputation + one-hot encoding for categorical features), selects the
headline model by cross-validated PR-AUC on the training set only, and
reports honest held-out test metrics including ROC-AUC, PR-AUC and recall
at both the default 0.5 threshold and a recall-targeted threshold chosen
from out-of-fold training predictions (never tuned on the test set).

Usage:
    python train.py            # full run; downloads data to data/ if absent
    python train.py --smoke    # small subset; writes results/metrics_smoke.json

Author: Abdulbasit Lukman
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
DATA_PATH = ROOT / "data" / "Telco-Customer-Churn.csv"
SEED = 42

NUMERIC = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def download_data() -> None:
    if DATA_PATH.exists() and DATA_PATH.stat().st_size > 100_000:
        return
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)


def load_data() -> tuple[pd.DataFrame, pd.Series, dict]:
    download_data()
    sha = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    df = pd.read_csv(DATA_PATH)
    # TotalCharges arrives as text: 11 blank cells, all tenure == 0
    # (brand-new accounts). Coerce blanks to NaN; the pipeline median-imputes
    # them using training data only.
    blank_total = int((df["TotalCharges"].astype(str).str.strip() == "").sum())
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    y = (df["Churn"] == "Yes").astype(int)
    X = df[NUMERIC + CATEGORICAL].copy()
    info = {
        "source_url": DATA_URL,
        "sha256": sha,
        "rows": int(len(df)),
        "columns_in_file": int(df.shape[1]),
        "churn_yes": int(y.sum()),
        "churn_no": int((1 - y).sum()),
        "churn_rate": float(y.mean()),
        "blank_total_charges_cells": blank_total,
        "blank_total_charges_all_tenure_zero": bool(
            (df.loc[df["TotalCharges"].isna(), "tenure"] == 0).all()
        ),
        "numeric_features": NUMERIC,
        "categorical_features": CATEGORICAL,
        "dropped_columns": ["customerID (identifier)", "Churn (target)"],
    }
    return X, y, info


def make_pipeline(model) -> Pipeline:
    """One preprocessing recipe for every model, fit on training data only.

    Scaling is required for logistic regression and harmless for the tree
    models, so all candidates see identically transformed inputs.
    """
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline([("preprocess", pre), ("model", model)])


def candidates() -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "logistic_regression_balanced": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500, min_samples_leaf=2, n_jobs=-1, random_state=SEED
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.06, random_state=SEED
        ),
    }


def metrics_at(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float((pred == y_true).mean()),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall_sensitivity": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, prob)),
        "pr_auc_average_precision": float(average_precision_score(y_true, prob)),
        "brier": float(brier_score_loss(y_true, prob)),
        "log_loss": float(log_loss(y_true, np.clip(prob, 1e-9, 1 - 1e-9))),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "flagged_for_retention": int(pred.sum()),
        "flagged_fraction": float(pred.mean()),
    }


def bootstrap_ci(y_true, prob, fn, n_boot=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(fn(y_true[idx], prob[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def threshold_for_recall(y_true, prob, target=0.80):
    """Highest threshold reaching >= target recall (on training OOF preds)."""
    order = np.argsort(-prob)
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    recall = tp / y_true.sum()
    hit = np.where(recall >= target)[0]
    if len(hit) == 0:
        return float(prob.min())
    return float(prob[order[hit[0]]])


SMOKE = False


def save_fig(fig, name):
    if SMOKE:  # smoke runs must not overwrite the full-run figures
        plt.close(fig)
        return
    path = ROOT / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  figure: figures/{name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="small subset, separate output")
    args = ap.parse_args()
    global SMOKE
    SMOKE = args.smoke
    t0 = time.time()

    X, y, info = load_data()
    if args.smoke:
        X, y = X.iloc[:1500].copy(), y.iloc[:1500].copy()
    print(f"Rows {len(X)}, churn rate {y.mean():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )
    ytr, yte = y_train.to_numpy(), y_test.to_numpy()
    print(f"Train {len(X_train)}  Test {len(X_test)}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, oof_probs, test_probs, fitted = {}, {}, {}, {}
    for name, model in candidates().items():
        pipe = make_pipeline(model)
        oof = cross_val_predict(pipe, X_train, ytr, cv=cv, method="predict_proba")[:, 1]
        pipe.fit(X_train, ytr)
        prob_test = pipe.predict_proba(X_test)[:, 1]
        oof_probs[name], test_probs[name], fitted[name] = oof, prob_test, pipe
        results[name] = {
            "cv_out_of_fold_train": metrics_at(ytr, oof, 0.5),
            "test": metrics_at(yte, prob_test, 0.5),
        }
        r = results[name]
        print(
            f"{name:32s} CV PR-AUC {r['cv_out_of_fold_train']['pr_auc_average_precision']:.3f} "
            f"CV ROC-AUC {r['cv_out_of_fold_train']['roc_auc']:.3f} | "
            f"test PR-AUC {r['test']['pr_auc_average_precision']:.3f} "
            f"test ROC-AUC {r['test']['roc_auc']:.3f} "
            f"test recall@0.5 {r['test']['recall_sensitivity']:.3f}"
        )

    # Headline selection: best cross-validated PR-AUC on training data only.
    # PR-AUC is the selection metric because churners are the minority class
    # (26.5%) and ranking them highly is the operational goal.
    headline = max(
        results, key=lambda k: results[k]["cv_out_of_fold_train"]["pr_auc_average_precision"]
    )
    print(f"Headline model (best CV PR-AUC): {headline}")
    prob_test = test_probs[headline]
    oof = oof_probs[headline]

    # Majority-class / prevalence baseline for context.
    baseline_prob = np.full(len(yte), ytr.mean())
    baseline = metrics_at(yte, baseline_prob, 0.5)

    # Recall-targeted operating point, chosen on OOF training predictions.
    thr = threshold_for_recall(ytr, oof, target=0.80)
    at_thr = metrics_at(yte, prob_test, thr)
    print(f"Recall-target threshold (train OOF): {thr:.3f} -> test recall "
          f"{at_thr['recall_sensitivity']:.3f}, precision {at_thr['precision']:.3f}")

    # Permutation importance of the headline pipeline, measured as drop in
    # test PR-AUC. Descriptive only; not used for model selection.
    perm = permutation_importance(
        fitted[headline], X_test, yte, n_repeats=10, random_state=SEED,
        scoring="average_precision", n_jobs=-1,
    )
    importance = sorted(
        (
            {"feature": f, "pr_auc_drop_mean": float(m), "pr_auc_drop_std": float(s)}
            for f, m, s in zip(X.columns, perm.importances_mean, perm.importances_std)
        ),
        key=lambda d: -d["pr_auc_drop_mean"],
    )

    # Churn rate by contract type (descriptive, full dataset).
    df_full = pd.concat([X.reset_index(drop=True), y.rename("Churn").reset_index(drop=True)], axis=1)
    by_contract = (
        df_full.groupby("Contract")["Churn"].agg(["mean", "count"]).round(4)
    )
    contract_stats = {
        str(k): {"churn_rate": float(v["mean"]), "n": int(v["count"])}
        for k, v in by_contract.iterrows()
    }

    out = {
        "dataset": info,
        "split": {
            "seed": SEED,
            "test_fraction": 0.20,
            "stratified": True,
            "train_n": int(len(X_train)),
            "test_n": int(len(X_test)),
            "train_churn_rate": float(ytr.mean()),
            "test_churn_rate": float(yte.mean()),
            "test_churners": int(yte.sum()),
        },
        "preprocessing": (
            "ColumnTransformer inside every pipeline, fit on training folds only: "
            "numeric = median imputation + StandardScaler; categorical = "
            "most-frequent imputation + OneHotEncoder(handle_unknown='ignore')."
        ),
        "selection_rule": "Highest 5-fold out-of-fold PR-AUC (average precision) on the training set",
        "candidate_models": results,
        "headline_model": headline,
        "headline_test_at_0.5": results[headline]["test"],
        "headline_test_roc_auc_bootstrap_95ci": bootstrap_ci(yte, prob_test, roc_auc_score),
        "headline_test_pr_auc_bootstrap_95ci": bootstrap_ci(
            yte, prob_test, average_precision_score
        ),
        "prevalence_baseline_test": baseline,
        "recall_targeted_threshold": {
            "target_recall_on_train_oof": 0.80,
            "threshold": thr,
            "chosen_from": "Out-of-fold predictions on the training set only",
            "test_at_threshold": at_thr,
        },
        "permutation_importance_test_pr_auc": importance,
        "churn_rate_by_contract_full_data": contract_stats,
        "smoke_run": bool(args.smoke),
        "runtime_seconds": round(time.time() - t0, 1),
    }

    # ---- Figures -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in test_probs.items():
        fpr, tpr, _ = roc_curve(yte, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(yte, p):.3f})")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curves — held-out test set"); ax.legend(fontsize=8)
    save_fig(fig, "roc_curve.svg")

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in test_probs.items():
        prec, rec, _ = precision_recall_curve(yte, p)
        ax.plot(rec, prec, label=f"{name} (PR-AUC {average_precision_score(yte, p):.3f})")
    ax.axhline(yte.mean(), ls="--", color="grey", label=f"Prevalence {yte.mean():.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision–recall curves — held-out test set"); ax.legend(fontsize=8)
    save_fig(fig, "precision_recall_curve.svg")

    cm = results[headline]["test"]["confusion_matrix"]
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(mat[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if mat[i, j] > mat.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], ["Stayed", "Churned"])
    ax.set_title(f"Confusion matrix — {headline}, threshold 0.5 (test)")
    save_fig(fig, "confusion_matrix.svg")

    names = list(results)
    x = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, [results[n]["cv_out_of_fold_train"]["pr_auc_average_precision"] for n in names],
           w, label="CV PR-AUC (train)")
    ax.bar(x + w / 2, [results[n]["test"]["pr_auc_average_precision"] for n in names],
           w, label="Test PR-AUC")
    ax.axhline(yte.mean(), ls="--", color="grey", label="Prevalence baseline")
    ax.set_xticks(x, [n.replace("_", "\n") for n in names], fontsize=8)
    ax.set_ylabel("PR-AUC (average precision)"); ax.legend(fontsize=8)
    ax.set_title("Model comparison — PR-AUC")
    save_fig(fig, "model_comparison.svg")

    top = importance[:10][::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh([d["feature"] for d in top], [d["pr_auc_drop_mean"] for d in top],
            xerr=[d["pr_auc_drop_std"] for d in top])
    ax.set_xlabel("Drop in test PR-AUC when feature is permuted")
    ax.set_title(f"Permutation importance — {headline} (top 10)")
    save_fig(fig, "permutation_importance.svg")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    order = ["Month-to-month", "One year", "Two year"]
    rates = [contract_stats[k]["churn_rate"] for k in order if k in contract_stats]
    labels = [k for k in order if k in contract_stats]
    ax.bar(labels, rates, color=["#c0392b", "#e67e22", "#27ae60"][: len(labels)])
    for i, r in enumerate(rates):
        ax.text(i, r + 0.01, f"{r:.1%}", ha="center")
    ax.set_ylabel("Churn rate"); ax.set_ylim(0, max(rates) * 1.2)
    ax.set_title("Observed churn rate by contract type (full dataset)")
    save_fig(fig, "churn_by_contract.svg")

    out_path = ROOT / "results" / ("metrics_smoke.json" if args.smoke else "metrics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Wrote {out_path} in {out['runtime_seconds']}s")


if __name__ == "__main__":
    main()
