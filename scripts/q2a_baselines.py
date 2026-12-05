"""Q2(a) baseline classifiers on the 5 saved train folds (no tuning, no validation/test).

Four models, each refitted from scratch on every fold's fit rows:
    majority_dummy  DummyClassifier(strategy="most_frequent")    (24 raw inputs, ignored)
    logreg          scaled profile + L2 LogisticRegression        (Q1(d) VALID condition)
    gnb             gnb profile (9 numeric + 1 ordinal, median impute) + GaussianNB
    knn             scaled profile + KNeighborsClassifier(5, uniform, Euclidean)

Inputs are FEATURES_MAIN (24 raw fields known at the end of the 1st semester).
Preprocessing and model sit in one Pipeline, so medians, one-hot categories and
scaler statistics are learned on fit rows only. All four models predict the same
held-out row_ids in each fold. Settings were fixed in the Q2(a) brief before the
run; the log1p count representation for GNB and all tuning belong to Q2(b).

Usage: python scripts/q2a_baselines.py
Exit status 1 if any integrity check fails.
"""
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_student_with_splits, sha256_file, student_train_folds  # noqa: E402
from ceng463.preprocess import feature_blocks, make_preprocessor  # noqa: E402

OUT = C.OUT_DIR / "q2a"
Q1D_OOF = C.OUT_DIR / "q1d_leakage" / "q1d_oof_predictions.csv"
FEATURES = list(C.FEATURES_MAIN)
LR_PARAMS = dict(solver="lbfgs", C=1.0, class_weight=None, max_iter=2000, random_state=C.SEED)
GNB_PARAMS = dict(var_smoothing=1e-9)
KNN_PARAMS = dict(n_neighbors=5, weights="uniform", metric="euclidean")
MODELS = {  # name -> (preprocessing profile or None, estimator class, params)
    "majority_dummy": (None, DummyClassifier, dict(strategy="most_frequent")),
    "logreg": ("scaled", LogisticRegression, LR_PARAMS),
    "gnb": ("gnb", GaussianNB, GNB_PARAMS),
    "knn": ("scaled", KNeighborsClassifier, KNN_PARAMS),
}
METRICS = ("macro_f1", "accuracy")

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def make_model(name):
    """New, unfitted estimator (inside a Pipeline when it has preprocessing)."""
    profile, cls, params = MODELS[name]
    clf = cls(**params)
    if profile is None:
        return clf
    return Pipeline([("prep", make_preprocessor(profile, FEATURES)), ("clf", clf)])


def knn_blas_free(Zfit, yfit, Zev, k):
    """Independent k-NN vote with squared Euclidean distances from plain broadcasting.

    Returns predictions and, per row, whether the k-th and (k+1)-th neighbour
    distances tie (a tie makes the neighbour set implementation-dependent).
    """
    classes = np.array(C.CLASS_ORDER)
    yidx = np.searchsorted(classes, yfit)
    pred, tie = [], []
    for z in Zev:
        d = ((Zfit - z) ** 2).sum(axis=1)
        order = np.argsort(d, kind="stable")
        votes = np.bincount(yidx[order[:k]], minlength=len(classes))
        pred.append(classes[votes.argmax()])  # sklearn breaks vote ties by first class too
        tie.append(bool(np.isclose(d[order[k - 1]], d[order[k]], rtol=0, atol=1e-9)))
    return np.array(pred), np.array(tie)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_student_with_splits()
    by_id = df.set_index("row_id")
    train_ids = set(df.loc[df.split == "train", "row_id"])
    blocks = feature_blocks(FEATURES)
    gnb_expected = blocks["numeric"]

    check("inputs == FEATURES_MAIN (24), no 2nd-semester/ambiguous/id/label field",
          len(FEATURES) == 24 and not set(FEATURES) & (set(C.FEATURES_LEAKAGE_ONLY) | set(C.FEATURES_AMBIGUOUS)
                                                       | {C.TARGET, "row_id", "split", "cv_fold"}))
    check("train split has 2,654 rows", len(train_ids) == 2654, len(train_ids))

    fold_rows, oof_parts, input_rows, fit_log, majority_rows = [], [], [], [], []
    membership = {}
    knn_check = {"n_rows": 0, "n_mismatch": 0, "n_mismatch_without_tie": 0, "n_tie_rows": 0}
    for name in MODELS:
        for k, fit_ids, eval_ids in student_train_folds(df):
            membership[(name, k)] = (tuple(fit_ids), tuple(eval_ids))
            Xfit, yfit = by_id.loc[fit_ids, FEATURES], by_id.loc[fit_ids, C.TARGET]
            Xev, yev = by_id.loc[eval_ids, FEATURES], by_id.loc[eval_ids, C.TARGET]
            model = make_model(name)                       # new estimator per model x fold
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model.fit(Xfit, yfit)
                pred = model.predict(Xev)
            n_conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
            # numpy 2.0 + macOS Accelerate BLAS raises spurious matmul RuntimeWarnings
            # (see Q1(d)); counted, and LR / k-NN predictions are re-derived without BLAS.
            n_rt = sum(issubclass(x.category, RuntimeWarning) for x in w)

            clf = model.named_steps["clf"] if isinstance(model, Pipeline) else model
            prep = model.named_steps["prep"] if isinstance(model, Pipeline) else None
            row = {"model": name, "fold": k, "n_fit": len(fit_ids), "n_eval": len(eval_ids),
                   "classes": ";".join(clf.classes_), "convergence_warnings": n_conv,
                   "blas_runtime_warnings": n_rt, "n_raw_inputs": len(prep.feature_names_in_) if prep else 24,
                   "n_model_inputs": int(clf.n_features_in_), "prep_rows_seen": None,
                   "model_rows_seen": None, "lr_n_iter": None, "blas_free_match": None}

            if prep is not None:
                num = prep.named_transformers_["num"]
                imp = num.named_steps["impute"]
                med_ok = np.allclose(imp.statistics_, Xfit[num_cols(prep)].median().to_numpy())
                row["fit_medians_match"] = bool(med_ok)
                if "scale" in num.named_steps:
                    row["prep_rows_seen"] = int(num.named_steps["scale"].n_samples_seen_)
                for pos, col in enumerate(prep.feature_names_in_):
                    used = next((n for n, _, cols in prep.transformers_ if n != "remainder" and col in cols), None)
                    if used is not None:
                        input_rows.append({"model": name, "fold": k, "raw_input_column": col, "block": used})
                Zfit, Zev = prep.transform(Xfit), prep.transform(Xev)

            if name == "majority_dummy":
                counts = yfit.value_counts()
                expected = counts.idxmax()
                row["model_rows_seen"] = int(round(clf.class_prior_.sum() * len(fit_ids)))
                row["dummy_pred_equals_fit_majority"] = bool((pred == expected).all())
                majority_rows.append({"fold": k, "fit_majority": expected, "dummy_prediction": pred[0],
                                      **{f"fit_count_{c}": int(counts.get(c, 0)) for c in C.CLASS_ORDER}})
            elif name == "logreg":
                row["lr_n_iter"] = int(clf.n_iter_.max())
                dec = np.einsum("ij,kj->ik", Zev, clf.coef_) + clf.intercept_
                row["blas_free_match"] = bool(np.isfinite(clf.coef_).all() and np.array_equal(
                    clf.classes_[dec.argmax(axis=1)], pred))
            elif name == "gnb":
                row["model_rows_seen"] = int(clf.class_count_.sum())
                row["var_smoothing"] = clf.var_smoothing
            elif name == "knn":
                row["model_rows_seen"] = int(clf.n_samples_fit_)
                row["knn_effective_metric"] = clf.effective_metric_
                bf, tie = knn_blas_free(Zfit, yfit.to_numpy(), Zev, KNN_PARAMS["n_neighbors"])
                mism = bf != pred
                row["blas_free_match"] = bool(not mism.any())
                knn_check["n_rows"] += len(pred)
                knn_check["n_mismatch"] += int(mism.sum())
                knn_check["n_mismatch_without_tie"] += int((mism & ~tie).sum())
                knn_check["n_tie_rows"] += int(tie.sum())
            fit_log.append(row)

            fold_rows.append({"model": name, "fold": k, "n_eval": len(eval_ids),
                              "macro_f1": f1_score(yev, pred, labels=C.CLASS_ORDER, average="macro",
                                                   zero_division=0),
                              "accuracy": accuracy_score(yev, pred)})
            oof_parts.append(pd.DataFrame({"row_id": eval_ids, "fold": k, "model": name,
                                           "y_true": yev.to_numpy(), "y_pred": pred}))

    # ---- integrity checks ------------------------------------------------------
    names = list(MODELS)
    for k in range(C.N_FOLDS):
        same = all(membership[(n, k)] == membership[(names[0], k)] for n in names)
        fit_ids, eval_ids = membership[(names[0], k)]
        check(f"fold {k}: identical fit/eval row_ids for all 4 models; disjoint; train split only",
              same and not set(fit_ids) & set(eval_ids) and set(fit_ids) | set(eval_ids) <= train_ids,
              f"fit={len(fit_ids)} eval={len(eval_ids)}")
    fl = pd.DataFrame(fit_log)
    check("class order == CLASS_ORDER for every fitted model", (fl.classes == ";".join(C.CLASS_ORDER)).all())
    sc = fl[fl.prep_rows_seen.notna()]
    check("LR/k-NN: scaler fitted on exactly the fit rows",
          len(sc) == 10 and (sc.prep_rows_seen == sc.n_fit).all())
    check("all preprocessing imputers: medians equal fit-row medians",
          fl.loc[fl.model != "majority_dummy", "fit_medians_match"].all())
    ms = fl[fl.model_rows_seen.notna()]
    check("dummy/GNB/k-NN: estimator saw exactly the fit rows", len(ms) == 15 and (ms.model_rows_seen == ms.n_fit).all())
    inp = pd.DataFrame(input_rows)
    scaled_ok = all(set(inp[(inp.model == m) & (inp.fold == k)].raw_input_column) == set(FEATURES)
                    for m in ("logreg", "knn") for k in range(C.N_FOLDS))
    check("LR and k-NN use all 24 FEATURES_MAIN raw inputs", scaled_ok)
    g = inp[inp.model == "gnb"]
    check("GNB uses exactly the 9 numeric + 1 ordinal inputs (numeric block only)",
          all(list(g[g.fold == k].raw_input_column) == gnb_expected for k in range(C.N_FOLDS))
          and set(g.block) == {"num"} and len(gnb_expected) == 10
          and len([c for c in gnb_expected if c in C.ORDINAL]) == 1, gnb_expected)
    check("GNB var_smoothing == 1e-9", (fl.loc[fl.model == "gnb", "var_smoothing"] == 1e-9).all())
    check("k-NN effective metric is Euclidean, k=5, uniform",
          set(fl.loc[fl.model == "knn", "knn_effective_metric"]) == {"euclidean"})
    check("LR: no convergence warning", fl.loc[fl.model == "logreg", "convergence_warnings"].sum() == 0,
          f"max n_iter={fl.lr_n_iter.max()} / {LR_PARAMS['max_iter']}")
    check("LR: predictions match BLAS-free einsum decision values",
          fl.loc[fl.model == "logreg", "blas_free_match"].all())
    check("k-NN: predictions match an independent broadcasting implementation "
          "(any mismatch only on k-th/(k+1)-th distance ties)",
          knn_check["n_mismatch_without_tie"] == 0, json.dumps(knn_check))
    check("dummy: every prediction equals the majority class of its fold's fit labels",
          fl.loc[fl.model == "majority_dummy", "dummy_pred_equals_fit_majority"].all())

    oof = pd.concat(oof_parts, ignore_index=True)
    for n in names:
        part = oof[oof.model == n]
        check(f"{n}: every one of the 2,654 train rows predicted exactly once out-of-fold",
              part.row_id.is_unique and set(part.row_id) == train_ids and len(part) == 2654, len(part))

    oof_wide = (oof.pivot(index=["row_id", "fold", "y_true"], columns="model", values="y_pred")
                .reset_index())
    oof_wide.columns.name = None
    oof_wide = oof_wide.rename(columns={n: f"pred_{n}" for n in names})
    oof_wide = oof_wide[["row_id", "fold", "y_true"] + [f"pred_{n}" for n in names]].sort_values("row_id")
    check("wide OOF table: 2,654 rows, no missing prediction",
          len(oof_wide) == 2654 and not oof_wide.isna().any().any())

    # LR vs saved Q1(d) VALID predictions, matched on row_id
    q1d = pd.read_csv(Q1D_OOF)
    cmp_ = oof_wide.merge(q1d[["row_id", "fold", "y_true", "pred_VALID"]], on="row_id", how="outer",
                          suffixes=("", "_q1d"), validate="one_to_one", indicator=True)
    n_unmatched = int((cmp_._merge != "both").sum())
    n_fold_diff = int((cmp_.fold != cmp_.fold_q1d).sum())
    n_lr_diff = int((cmp_.pred_logreg != cmp_.pred_VALID).sum())
    check("Q1(d) OOF file covers the same 2,654 row_ids with the same fold and y_true",
          n_unmatched == 0 and n_fold_diff == 0 and (cmp_.y_true == cmp_.y_true_q1d).all(),
          f"unmatched={n_unmatched}, fold differences={n_fold_diff}")
    check("logreg predictions identical to Q1(d) pred_VALID by row_id", n_lr_diff == 0,
          f"mismatches={n_lr_diff}")
    cmp_.loc[cmp_.pred_logreg != cmp_.pred_VALID,
             ["row_id", "fold", "y_true", "pred_logreg", "pred_VALID"]].to_csv(
        OUT / "q2a_logreg_vs_q1d_mismatches.csv", index=False)

    # ---- outputs ---------------------------------------------------------------
    scores = pd.DataFrame(fold_rows)
    ok = True
    for (n, k), part in oof.groupby(["model", "fold"]):
        r = scores[(scores.model == n) & (scores.fold == k)].iloc[0]
        ok &= np.isclose(f1_score(part.y_true, part.y_pred, labels=C.CLASS_ORDER, average="macro",
                                  zero_division=0), r.macro_f1, atol=1e-12)
        ok &= np.isclose(accuracy_score(part.y_true, part.y_pred), r.accuracy, atol=1e-12)
    check("fold metrics reproduce from the saved OOF predictions", ok)

    summary = []
    for n in names:
        for m in METRICS:
            x = scores.loc[scores.model == n, m]
            summary.append({"model": n, "metric": m, "mean": x.mean(), "sd_sample": x.std(ddof=1),
                            "min": x.min(), "max": x.max(), "n_folds": len(x)})
    summ = pd.DataFrame(summary)
    wide_scores = scores.pivot(index="fold", columns="model", values=list(METRICS))
    wide_scores.columns = [f"{m}_{n}" for m, n in wide_scores.columns]
    wide_scores = wide_scores[[f"{m}_{n}" for m in METRICS for n in names]].reset_index()

    scores.to_csv(OUT / "q2a_fold_scores.csv", index=False)
    wide_scores.to_csv(OUT / "q2a_fold_scores_wide.csv", index=False)
    summ.to_csv(OUT / "q2a_summary.csv", index=False)
    oof_wide.to_csv(OUT / "q2a_oof_predictions.csv", index=False)
    pd.DataFrame(majority_rows).to_csv(OUT / "q2a_dummy_majority.csv", index=False)
    inp.to_csv(OUT / "q2a_input_columns.csv", index=False)
    fl.to_csv(OUT / "q2a_fit_log.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "q2a_checks.csv", index=False)

    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q2(a) baseline classifiers (fixed settings, 5 saved train folds)",
        "inputs": FEATURES, "gnb_inputs": gnb_expected,
        "models": {n: {"preprocessing_profile": p, "estimator": cls.__name__, **params}
                   for n, (p, cls, params) in MODELS.items()},
        "class_order": C.CLASS_ORDER,
        "rows_used": "train split only (2,654 rows), 5 saved folds; validation and final test not used",
        "summary": summ.to_dict("records"),
        "logreg_vs_q1d_valid_mismatches": n_lr_diff,
        "knn_blas_free_check": knn_check,
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"student_splits.csv": sha256_file(C.SPLIT_DIR / "student_splits.csv"),
                          "q1d_oof_predictions.csv": sha256_file(Q1D_OOF)},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(OUT / "q2a_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=lambda o: None if pd.isna(o) else o)

    pd.set_option("display.width", 200)
    print("\n", wide_scores.round(4).to_string(index=False))
    print("\n", summ.round(4).to_string(index=False))
    print("\n", pd.DataFrame(majority_rows).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


def num_cols(prep):
    return next(cols for n, _, cols in prep.transformers_ if n == "num")


if __name__ == "__main__":
    sys.exit(main())
