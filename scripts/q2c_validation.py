"""Q2(c) validation evaluation of the frozen Q2(b) settings (+ Majority Dummy).

The three tuned settings are read from outputs/q2b/q2b_selected.json and built
with the Q2(b) pipeline constructor (scripts/q2b_tuning.make_model):
    logreg  C=0.1, class_weight="balanced" (scaled profile)
    gnb     var_smoothing=1e-3, raw counts (gnb profile, 10 inputs)
    knn     k=9, uniform, nominal+binary block weight 0.5 (scaled profile, Euclidean)
    majority_dummy  DummyClassifier(strategy="most_frequent")
Each model is fitted once on the 2,654 train rows; the 885 validation rows are
only transformed and predicted. Settings were chosen by Q2(b) train CV; the
final test split (Q5) is never loaded into a model.

Per model: Accuracy, Macro-F1, per-class Precision/Recall/F1/support
(zero_division=0), raw-count confusion matrix (rows = true, columns = predicted),
per-class one-vs-rest ROC-AUC from predict_proba and their unweighted mean.
Probability columns are re-ordered from model.classes_ to CLASS_ORDER.

Usage: python scripts/q2c_validation.py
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
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_student_with_splits, sha256_file  # noqa: E402
from q2b_tuning import FEATURES, N_NUM, NUM_COLS, knn_reference, make_model  # noqa: E402

OUT = C.OUT_DIR / "q2c"
SELECTED = C.OUT_DIR / "q2b" / "q2b_selected.json"
CLASSES = list(C.CLASS_ORDER)
MODELS = ["majority_dummy", "logreg", "gnb", "knn"]
EXPECTED = {  # frozen settings stated in the Q2(c) task; must equal q2b_selected.json
    "logreg": {"C": 0.1, "class_weight": "balanced"},
    "gnb": {"var_smoothing": 1e-3, "representation": "raw"},
    "knn": {"n_neighbors": 9, "weights": "uniform", "block_weight": 0.5},
}

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def frozen_candidates():
    sel = json.loads(SELECTED.read_text(encoding="utf-8"))["selected"]
    cands = {}
    for fam, exp in EXPECTED.items():
        c = dict(sel[fam])
        if "n_neighbors" in c:
            c["n_neighbors"] = int(c["n_neighbors"])
        cands[fam] = c
    ok = all(all(cands[f][k] == v for k, v in exp.items()) for f, exp in EXPECTED.items())
    check("frozen settings from q2b_selected.json equal the task's settings", ok,
          {f: cands[f]["candidate_id"] for f in cands})
    return cands


def metrics_from(y, pred, P):
    """All Q2(c) metrics from labels, predictions and CLASS_ORDER-aligned probabilities."""
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    auc = [roc_auc_score((y == c).astype(int), P[:, j]) for j, c in enumerate(CLASSES)]
    cm = confusion_matrix(y, pred, labels=CLASSES)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
            "precision": prec, "recall": rec, "f1": f1, "support": sup, "auc": np.array(auc),
            "macro_ovr_auc": float(np.mean(auc)), "cm": cm}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_student_with_splits()
    by_id = df.set_index("row_id")
    tr_ids = df.loc[df.split == "train", "row_id"].to_numpy()
    va_ids = df.loc[df.split == "val", "row_id"].to_numpy()
    te_ids = set(df.loc[df.split == "test", "row_id"])
    check("split sizes: 2,654 train / 885 validation, disjoint",
          len(tr_ids) == 2654 and len(va_ids) == 885 and not set(tr_ids) & set(va_ids),
          f"train={len(tr_ids)} val={len(va_ids)} test={len(te_ids)}")
    cands = frozen_candidates()

    Xtr, ytr = by_id.loc[tr_ids, FEATURES], by_id.loc[tr_ids, C.TARGET]
    Xva, yva = by_id.loc[va_ids, FEATURES], by_id.loc[va_ids, C.TARGET].to_numpy()
    used_ids = set(tr_ids) | set(va_ids)
    tr_med = Xtr[NUM_COLS].median().to_numpy()

    results, fit_log, pred_files = {}, [], {}
    for name in MODELS:
        model = DummyClassifier(strategy="most_frequent") if name == "majority_dummy" else make_model(cands[name])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            model.fit(Xtr, ytr)                       # train rows only
            pred = model.predict(Xva)                 # validation: transform + predict only
            proba = model.predict_proba(Xva)
        clf = model.named_steps["clf"] if isinstance(model, Pipeline) else model
        order = [list(clf.classes_).index(c) for c in CLASSES]
        P = proba[:, order]                           # model.classes_ -> CLASS_ORDER
        row = {"model": name, "setting": cands[name]["candidate_id"] if name in cands else "most_frequent",
               "n_fit": len(tr_ids), "n_eval": len(va_ids), "model_classes": ";".join(clf.classes_),
               "proba_column_order_index": ";".join(map(str, order)),
               "convergence_warnings": sum(issubclass(x.category, ConvergenceWarning) for x in w),
               "blas_runtime_warnings": sum(issubclass(x.category, RuntimeWarning) for x in w),
               "proba_rows_sum_to_1": bool(np.allclose(P.sum(axis=1), 1)),
               "pred_equals_argmax_proba": bool(np.array_equal(np.array(CLASSES)[P.argmax(axis=1)], pred))}
        if isinstance(model, Pipeline):
            prep = model.named_steps["prep"]
            num = prep.named_transformers_["num"]
            row["fit_medians_match_train"] = bool(np.allclose(num.named_steps["impute"].statistics_, tr_med))
            if "scale" in num.named_steps:
                row["scaler_rows_seen"] = int(num.named_steps["scale"].n_samples_seen_)
            row["n_raw_inputs"] = len(prep.feature_names_in_)
            Zva = model[:-1].transform(Xva)
        if name == "majority_dummy":
            cnt = ytr.value_counts()
            row["train_majority"] = cnt.idxmax()
            row["dummy_pred_equals_train_majority"] = bool((pred == cnt.idxmax()).all())
            row["dummy_prior_equals_train_freq"] = bool(np.allclose(
                clf.class_prior_, (cnt.reindex(clf.classes_) / len(ytr)).to_numpy()))
            row["dummy_proba_constant"] = bool((P == P[0]).all())
        elif name == "logreg":
            dec = np.einsum("ij,kj->ik", Zva, clf.coef_) + clf.intercept_
            e = np.exp(dec - dec.max(axis=1, keepdims=True))
            row["blas_free_match"] = bool(np.isfinite(clf.coef_).all()
                                          and np.array_equal(clf.classes_[dec.argmax(axis=1)], pred)
                                          and np.allclose(e / e.sum(axis=1, keepdims=True), proba, atol=1e-10))
            got = compute_class_weight("balanced", classes=clf.classes_, y=ytr)
            exp_w = len(ytr) / (3 * ytr.value_counts().reindex(clf.classes_).to_numpy())
            row["balanced_weights_from_train"] = bool(np.allclose(got, exp_w))
            row["class_weights"] = ";".join(f"{x:.6f}" for x in exp_w)
            row["lr_n_iter"] = int(clf.n_iter_.max())
        elif name == "gnb":
            row["model_rows_seen"] = int(clf.class_count_.sum())
            row["n_model_inputs"] = int(clf.n_features_in_)
            row["epsilon"] = float(clf.epsilon_)
        elif name == "knn":
            row["model_rows_seen"] = int(clf.n_samples_fit_)
            Ztr = model[:-1].transform(Xtr)
            Z1 = make_model({**cands["knn"], "block_weight": 1})[:-1].fit(Xtr, ytr)
            row["block_weight_applied"] = bool(
                np.array_equal(Ztr[:, :N_NUM], Z1.transform(Xtr)[:, :N_NUM])
                and np.allclose(Ztr[:, N_NUM:], np.sqrt(0.5) * Z1.transform(Xtr)[:, N_NUM:]))
            ref = knn_reference(Ztr, ytr.to_numpy(), Zva, [cands["knn"]["n_neighbors"]])
            rp, tie, vtie = ref[(cands["knn"]["n_neighbors"], "uniform")]
            mism = rp != pred
            row["blas_free_mismatch"] = int(mism.sum())
            row["blas_free_mismatch_unexplained"] = int((mism & ~tie & ~vtie).sum())
            row["vote_ties"] = int(vtie.sum())
        fit_log.append(row)

        pdf = pd.DataFrame({"row_id": va_ids, "y_true": yva, "y_pred": pred,
                            **{f"p_{c}": P[:, j] for j, c in enumerate(CLASSES)}}).sort_values("row_id")
        path = OUT / f"q2c_predictions_{name}.csv"
        pdf.to_csv(path, index=False, float_format="%.17g")
        pred_files[name] = path
        results[name] = metrics_from(yva, pred, P)
        # cross-check the per-class OvR mean against sklearn's multiclass formulation
        results[name]["auc_sklearn_ovr_macro"] = roc_auc_score(yva, P, multi_class="ovr", average="macro",
                                                               labels=CLASSES)

    # ---- tables ------------------------------------------------------------------------
    summ, per_cls, cm_rows = [], [], []
    for name in MODELS:
        r = results[name]
        summ.append({"model": name, "setting": fit_log[MODELS.index(name)]["setting"],
                     "accuracy": r["accuracy"], "macro_f1": r["macro_f1"], "macro_ovr_roc_auc": r["macro_ovr_auc"],
                     "n_validation": len(va_ids)})
        for j, c in enumerate(CLASSES):
            per_cls.append({"model": name, "class": c, "precision": r["precision"][j], "recall": r["recall"][j],
                            "f1": r["f1"][j], "support": int(r["support"][j]),
                            "n_predicted": int(r["cm"][:, j].sum()), "ovr_roc_auc": r["auc"][j]})
            cm_rows.append({"model": name, "true_class": c,
                            **{f"pred_{p}": int(r["cm"][j, i]) for i, p in enumerate(CLASSES)},
                            "row_total": int(r["cm"][j].sum())})
    summ, per_cls, cms = pd.DataFrame(summ), pd.DataFrame(per_cls), pd.DataFrame(cm_rows)
    fl = pd.DataFrame(fit_log)

    # ---- integrity checks ------------------------------------------------------------------
    check("no final-test row used for fit or prediction", not used_ids & te_ids)
    saved = {n: pd.read_csv(p) for n, p in pred_files.items()}
    check("each model predicted the same 885 validation row_ids exactly once",
          all(len(s) == 885 and s.row_id.is_unique and set(s.row_id) == set(va_ids) for s in saved.values())
          and all(np.array_equal(saved[n].row_id, saved[MODELS[0]].row_id) for n in MODELS))
    check("saved y_true matches the split file for every model",
          all((s.y_true.to_numpy() == by_id.loc[s.row_id, C.TARGET].to_numpy()).all() for s in saved.values()))
    check("model.classes_ cover CLASS_ORDER; probabilities re-ordered to Dropout/Enrolled/Graduate",
          all(set(x.split(";")) == set(CLASSES) for x in fl.model_classes), dict(zip(fl.model, fl.model_classes)))
    check("aligned probabilities: rows sum to 1 and argmax == predicted class (all models)",
          fl.proba_rows_sum_to_1.all() and fl.pred_equals_argmax_proba.all())
    pp = fl[fl.model != "majority_dummy"]
    check("pipelines: imputation medians == train medians; 24 raw inputs (LR/k-NN), 10 (GNB)",
          pp.fit_medians_match_train.all()
          and (pp.set_index("model").n_raw_inputs.reindex(["logreg", "knn"]) == 24).all()
          and int(pp.set_index("model").at["gnb", "n_model_inputs"]) == 10)
    check("scalers (LR, k-NN) and estimators (GNB, k-NN) saw exactly the 2,654 train rows",
          (fl.scaler_rows_seen.dropna() == 2654).all() and len(fl.scaler_rows_seen.dropna()) == 2
          and (fl.model_rows_seen.dropna() == 2654).all() and len(fl.model_rows_seen.dropna()) == 2)
    d = fl.set_index("model")
    check("dummy: majority and class prior learned from train labels; constant probabilities",
          d.at["majority_dummy", "dummy_pred_equals_train_majority"]
          and d.at["majority_dummy", "dummy_prior_equals_train_freq"] and d.at["majority_dummy", "dummy_proba_constant"],
          f"majority={d.at['majority_dummy', 'train_majority']}")
    check("dummy: per-class OvR ROC-AUC == 0.5 for constant scores",
          np.allclose(results["majority_dummy"]["auc"], 0.5), results["majority_dummy"]["auc"].tolist())
    check("LR balanced weights from train labels; predictions and probabilities match BLAS-free softmax",
          d.at["logreg", "balanced_weights_from_train"] and d.at["logreg", "blas_free_match"],
          f"weights={d.at['logreg', 'class_weights']}")
    check("LR: no convergence warning", d.at["logreg", "convergence_warnings"] == 0,
          f"n_iter={d.at['logreg', 'lr_n_iter']}")
    check("k-NN: nominal+binary columns scaled by sqrt(0.5), numeric block unchanged",
          d.at["knn", "block_weight_applied"])
    check("k-NN: predictions match BLAS-free reference (mismatches only on distance/vote ties)",
          d.at["knn", "blas_free_mismatch_unexplained"] == 0,
          f"mismatch={d.at['knn', 'blas_free_mismatch']}, vote ties={d.at['knn', 'vote_ties']}")
    check("confusion matrices: total 885, row totals == class support",
          all(cms[cms.model == n].row_total.sum() == 885 for n in MODELS)
          and (cms.row_total.to_numpy() == per_cls.support.to_numpy()).all())
    check("accuracy == confusion-matrix diagonal / 885",
          all(np.isclose(np.trace(results[n]["cm"]) / 885, results[n]["accuracy"]) for n in MODELS))
    check("per-class OvR mean == sklearn roc_auc_score(multi_class='ovr', average='macro')",
          all(np.isclose(results[n]["macro_ovr_auc"], results[n]["auc_sklearn_ovr_macro"], atol=1e-12)
              for n in MODELS))
    ok = True
    for n, s in saved.items():
        r2 = metrics_from(s.y_true.to_numpy(), s.y_pred.to_numpy(), s[[f"p_{c}" for c in CLASSES]].to_numpy())
        r = results[n]
        ok &= np.isclose(r2["accuracy"], r["accuracy"], atol=1e-12) and np.isclose(r2["macro_f1"], r["macro_f1"],
                                                                                   atol=1e-12)
        ok &= all(np.allclose(r2[k], r[k], atol=1e-12) for k in ("precision", "recall", "f1", "support", "auc"))
        ok &= np.array_equal(r2["cm"], r["cm"]) and np.isclose(r2["macro_ovr_auc"], r["macro_ovr_auc"], atol=1e-12)
    check("all metrics and confusion matrices reproduce from the saved prediction files", ok)

    # ---- write -------------------------------------------------------------------------------
    summ.to_csv(OUT / "q2c_metrics.csv", index=False)
    per_cls.to_csv(OUT / "q2c_per_class_metrics.csv", index=False)
    cms.to_csv(OUT / "q2c_confusion_matrices.csv", index=False)
    fl.to_csv(OUT / "q2c_fit_log.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "q2c_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q2(c) validation evaluation of frozen Q2(b) settings + Majority Dummy",
        "fit_rows": "train split (2,654 rows), one fit per model",
        "evaluation_rows": "validation split (885 rows), transform + predict only",
        "final_test": "not used (reserved for Q5)",
        "settings": {**{f: {k: v for k, v in cands[f].items()
                            if k in ("candidate_id", "C", "class_weight", "var_smoothing", "representation",
                                     "n_neighbors", "weights", "block_weight")} for f in cands},
                     "majority_dummy": {"strategy": "most_frequent"}},
        "class_order": CLASSES,
        "roc_auc": "per-class one-vs-rest from predict_proba (aligned to class order), unweighted mean of the three",
        "metrics": summ.to_dict("records"),
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"student_splits.csv": sha256_file(C.SPLIT_DIR / "student_splits.csv"),
                          "q2b_selected.json": sha256_file(SELECTED)},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(OUT / "q2c_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 200)
    print("\n", summ.round(4).to_string(index=False))
    print("\n", per_cls.round(4).to_string(index=False))
    print("\n", cms.to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
