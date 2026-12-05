"""Q4(a) four tree / ensemble classifiers at their starting (default) settings + the Q2 reference LR.

Models (all on the same 24 raw inputs, FEATURES_MAIN):
    decision_tree      tree profile   -> DecisionTreeClassifier(random_state=463)
    random_forest      tree profile   -> RandomForestClassifier(random_state=463)
    adaboost           tree profile   -> AdaBoostClassifier(random_state=463)
    gradient_boosting  tree profile   -> GradientBoostingClassifier(random_state=463)
    logreg_ref         scaled profile -> LogisticRegression(C=0.1, class_weight="balanced",
                                         solver="lbfgs", max_iter=2000, random_state=463)
Only random_state is set on the tree models; every other parameter is the
scikit-learn 1.6.1 default (the full get_params() is saved). The LR reference
is the frozen Q2(b) candidate, rebuilt with scripts/q2b_tuning.make_model.

Rows. Test row_ids are taken from the saved membership file and the test rows
are dropped right after loading, before any model frame is built; no final-test
input or label enters a fit, a prediction or an output file. The frames given
to the pipelines contain only the 24 raw inputs (no Target, row_id, split,
cv_fold, 2nd-semester or ambiguous-time column).

    CV          5 saved stratified folds of the 2,654 train rows; for every fold a
                fresh pipeline (preprocessing + model) is fit on the fold's fit rows
                and predicts its held-out rows (2,654 out-of-fold predictions).
    validation  one fresh pipeline per model fit on the 2,654 train rows; the 885
                validation rows are only transformed and predicted.
Imputation, one-hot encoding and (LR only) scaling are learned inside the
pipeline, so on the fit rows only; the fit log verifies this per fit.

Metrics: Macro-F1 and Accuracy (labels in CLASS_ORDER, zero_division=0); per fold,
unweighted 5-fold mean and sample SD (ddof=1); validation scores. No
hyperparameter search (Q4(b-d)) and no final test (Q5).

Usage: python scripts/q4a_baselines.py [--out-dir DIR]   (default: outputs/q4a)
Exit status 1 if any check fails.
"""
import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
from ceng463 import data as D  # noqa: E402
from ceng463.preprocess import feature_blocks, make_preprocessor  # noqa: E402
from q2b_tuning import make_model as q2b_make_model  # noqa: E402

FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)
CLASSES = list(C.CLASS_ORDER)
SELECTED = C.OUT_DIR / "q2b" / "q2b_selected.json"
Q2B_OOF = C.OUT_DIR / "q2b" / "q2b_oof_predictions.csv"
Q2C_PRED = C.OUT_DIR / "q2c" / "q2c_predictions_logreg.csv"
LR_REF_ID = "lr_C0.1_cwbalanced"
MODELS = ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "logreg_ref"]
PROFILE = {"decision_tree": "tree", "random_forest": "tree", "adaboost": "tree",
           "gradient_boosting": "tree", "logreg_ref": "scaled"}
EXCLUDED = ([(c, "2nd semester (after prediction time)") for c in C.TIER_SEM2]
            + [(c, "ambiguous reference time (sensitivity only, not used)") for c in C.TIER_AMBIGUOUS]
            + [(C.TARGET, "target label"), ("row_id", "row identifier"),
               ("split", "split membership"), ("cv_fold", "fold membership")])

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def lr_reference_candidate():
    sel = json.loads(SELECTED.read_text(encoding="utf-8"))["selected"]["logreg"]
    return {"candidate_id": sel["candidate_id"], "family": "logreg", "C": sel["C"],
            "class_weight": sel["class_weight"]}


def make_model(name):
    if name == "logreg_ref":
        return q2b_make_model(lr_reference_candidate())
    est = {"decision_tree": DecisionTreeClassifier, "random_forest": RandomForestClassifier,
           "adaboost": AdaBoostClassifier, "gradient_boosting": GradientBoostingClassifier}[name]
    return Pipeline([("prep", make_preprocessor("tree", FEATURES)), ("clf", est(random_state=C.SEED))])


def load_dev_frame():
    """Train + validation rows only; test rows are dropped before anything else is built."""
    membership = pd.read_csv(C.SPLIT_DIR / "student_splits.csv", usecols=["row_id", "split", "cv_fold"])
    test_ids = set(membership.loc[membership.split == "test", "row_id"])
    df = D.load_student_with_splits()
    dev = df.loc[df.split.isin(["train", "val"])].copy()
    del df
    return dev.set_index("row_id", drop=False), membership, test_ids


def mode_min(s):
    """SimpleImputer(most_frequent) tie rule: smallest of the most frequent values."""
    return s.mode().min()


def inspect_fit(model, name, Xfit):
    """Verify that every learned preprocessing statistic comes from the fit rows Xfit."""
    prep = model.named_steps["prep"]
    out = {"raw_inputs_seen": ";".join(prep.feature_names_in_),
           "n_raw_inputs": len(prep.feature_names_in_)}
    num = prep.named_transformers_["num"]
    out["num_median_from_fit_rows"] = bool(np.allclose(num.named_steps["impute"].statistics_,
                                                       Xfit[BLOCKS["numeric"]].median().to_numpy()))
    if "scale" in num.named_steps:
        sc = num.named_steps["scale"]
        imp = Xfit[BLOCKS["numeric"]].fillna(Xfit[BLOCKS["numeric"]].median())
        out["scaler_rows_seen"] = int(sc.n_samples_seen_)
        out["scaler_mean_from_fit_rows"] = bool(np.allclose(sc.mean_, imp.mean().to_numpy()))
        out["scaler_var_from_fit_rows"] = bool(np.allclose(sc.var_, imp.var(ddof=0).to_numpy()))
    nom = prep.named_transformers_["nom"]
    out["nom_mode_from_fit_rows"] = bool(all(
        nom.named_steps["impute"].statistics_[i] == mode_min(Xfit[c]) for i, c in enumerate(BLOCKS["nominal"])))
    out["onehot_categories_from_fit_rows"] = bool(all(
        np.array_equal(nom.named_steps["onehot"].categories_[i],
                       np.sort(Xfit[c].fillna(mode_min(Xfit[c])).unique()))
        for i, c in enumerate(BLOCKS["nominal"])))
    out["bin_mode_from_fit_rows"] = bool(all(
        prep.named_transformers_["bin"].named_steps["impute"].statistics_[i] == mode_min(Xfit[c])
        for i, c in enumerate(BLOCKS["binary"])))
    names = prep.get_feature_names_out()
    out["n_model_columns"] = len(names)
    out["model_columns_from_24_inputs"] = bool(all(
        n.split("__", 1)[1] in FEATURES or n.split("__", 1)[1].rsplit("_", 1)[0] in BLOCKS["nominal"]
        for n in names))
    clf = model.named_steps["clf"]
    out["clf_n_features_in"] = int(clf.n_features_in_)
    out["model_classes"] = ";".join(clf.classes_)
    if name == "decision_tree":
        out["root_samples"] = int(clf.tree_.n_node_samples[0])
        out["tree_depth"] = int(clf.get_depth())
        out["tree_leaves"] = int(clf.get_n_leaves())
    elif name == "random_forest":
        out["n_trees"] = len(clf.estimators_)
        out["mean_tree_depth"] = float(np.mean([t.get_depth() for t in clf.estimators_]))
        out["mean_tree_leaves"] = float(np.mean([t.get_n_leaves() for t in clf.estimators_]))
    elif name == "adaboost":
        out["n_estimators_fitted"] = len(clf.estimators_)
        out["stump_depths"] = ";".join(sorted({str(t.get_depth()) for t in clf.estimators_}))
    elif name == "gradient_boosting":
        out["n_estimators_fitted"] = int(clf.n_estimators_)
        out["init_prior_matches_fit_labels"] = None   # filled by caller (needs y)
    else:
        out["lr_n_iter"] = int(clf.n_iter_.max())
    return out


def scores(y, pred):
    return {"macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, pred)}


def fit_predict(name, Xfit, yfit, Xev):
    model = make_model(name)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.fit(Xfit, yfit)
        pred = model.predict(Xev)
        proba = model.predict_proba(Xev)
    clf = model.named_steps["clf"]
    order = [list(clf.classes_).index(c) for c in CLASSES]
    P = proba[:, order]
    info = inspect_fit(model, name, Xfit)
    if name == "gradient_boosting":
        freq = yfit.value_counts(normalize=True).reindex(clf.classes_).to_numpy()
        info["init_prior_matches_fit_labels"] = bool(np.allclose(clf.init_.class_prior_, freq))
    info.update({"convergence_warnings": sum(issubclass(x.category, ConvergenceWarning) for x in w),
                 "runtime_warnings": sum(issubclass(x.category, RuntimeWarning) for x in w),
                 "other_warnings": "; ".join(sorted({f"{x.category.__name__}: {str(x.message)[:80]}" for x in w
                                                     if not issubclass(x.category,
                                                                       (ConvergenceWarning, RuntimeWarning))})),
                 "proba_rows_sum_to_1": bool(np.allclose(P.sum(axis=1), 1)),
                 "pred_equals_argmax_proba": bool(np.array_equal(np.array(CLASSES)[P.argmax(axis=1)], pred))})
    return model, pred, P, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q4a", help="output directory (default: outputs/q4a)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    dev, membership, test_ids = load_dev_frame()
    tr_ids = dev.loc[dev.split == "train", "row_id"].sort_values().to_numpy()
    va_ids = dev.loc[dev.split == "val", "row_id"].sort_values().to_numpy()
    check("analysis frame holds only train + validation rows (test rows dropped after load)",
          len(dev) == 3539 and not set(dev.row_id) & test_ids and len(test_ids) == 885,
          f"train={len(tr_ids)} val={len(va_ids)} test_ids_excluded={len(test_ids)}")
    check("split sizes 2,654 train / 885 validation, disjoint",
          len(tr_ids) == 2654 and len(va_ids) == 885 and not set(tr_ids) & set(va_ids))
    check("model inputs = the 24 fixed raw inputs (FEATURES_MAIN, 18 enrollment + 6 first-semester)",
          len(FEATURES) == 24 and FEATURES == C.TIER_ENROLLMENT + C.TIER_SEM1
          and FEATURES == json.loads((C.SPLIT_DIR / "split_manifest.json").read_text())["student"]
          ["feature_sets"]["main"])
    check("no excluded column (2nd semester, ambiguous-time, Target, row_id, split, cv_fold) is a model input",
          not {c for c, _ in EXCLUDED} & set(FEATURES), [c for c, _ in EXCLUDED if c in FEATURES])
    lr_cand = lr_reference_candidate()
    check("LR reference = frozen Q2(b) selection C=0.1, class_weight='balanced'",
          lr_cand["candidate_id"] == LR_REF_ID and lr_cand["C"] == 0.1 and lr_cand["class_weight"] == "balanced",
          lr_cand)

    X = dev[FEATURES]                                 # the only columns any model ever receives
    y = dev[C.TARGET]

    # ---- CV on the 5 saved train folds ----------------------------------------------------------
    folds = list(D.student_train_folds(dev))
    oof_rows, fold_rows, fit_log, role = [], [], [], {}
    for k, fit_ids, ev_ids in folds:
        role[f"cv_fold{k}"] = (fit_ids, ev_ids)
        for name in MODELS:
            model, pred, P, info = fit_predict(name, X.loc[fit_ids], y.loc[fit_ids], X.loc[ev_ids])
            yev = y.loc[ev_ids].to_numpy()
            s = scores(yev, pred)
            fold_rows.append({"model": name, "fold": k, "n_fit": len(fit_ids), "n_eval": len(ev_ids), **s})
            fit_log.append({"stage": f"cv_fold{k}", "model": name, "n_fit": len(fit_ids), "n_eval": len(ev_ids),
                            "fit_eval_overlap": len(set(fit_ids) & set(ev_ids)),
                            "fit_rows_all_train": bool(dev.loc[fit_ids, "split"].eq("train").all()),
                            "eval_rows_all_train": bool(dev.loc[ev_ids, "split"].eq("train").all()),
                            "test_rows_used": len((set(fit_ids) | set(ev_ids)) & test_ids), **info})
            oof_rows.append(pd.DataFrame({"model": name, "row_id": ev_ids, "cv_fold": k, "y_true": yev,
                                          "y_pred": pred, **{f"p_{c}": P[:, j] for j, c in enumerate(CLASSES)}}))

    # ---- validation: fit on all 2,654 train rows, predict the 885 validation rows ------------------
    role["validation"] = (tr_ids, va_ids)
    val_rows, val_pred_rows = [], []
    for name in MODELS:
        model, pred, P, info = fit_predict(name, X.loc[tr_ids], y.loc[tr_ids], X.loc[va_ids])
        yva = y.loc[va_ids].to_numpy()
        val_rows.append({"model": name, "n_fit": len(tr_ids), "n_eval": len(va_ids), **scores(yva, pred)})
        fit_log.append({"stage": "validation", "model": name, "n_fit": len(tr_ids), "n_eval": len(va_ids),
                        "fit_eval_overlap": len(set(tr_ids) & set(va_ids)),
                        "fit_rows_all_train": bool(dev.loc[tr_ids, "split"].eq("train").all()),
                        "eval_rows_all_val": bool(dev.loc[va_ids, "split"].eq("val").all()),
                        "test_rows_used": len((set(tr_ids) | set(va_ids)) & test_ids), **info})
        val_pred_rows.append(pd.DataFrame({"model": name, "row_id": va_ids, "y_true": yva, "y_pred": pred,
                                           **{f"p_{c}": P[:, j] for j, c in enumerate(CLASSES)}}))

    folds_df = pd.DataFrame(fold_rows)
    oof = pd.concat(oof_rows).sort_values(["model", "row_id"], key=lambda s: s.map(MODELS.index)
                                          if s.name == "model" else s).reset_index(drop=True)
    val_df = pd.DataFrame(val_rows)
    vpred = pd.concat(val_pred_rows).reset_index(drop=True)
    fl = pd.DataFrame(fit_log)
    summ = []
    for name in MODELS:
        f = folds_df[folds_df.model == name]
        v = val_df[val_df.model == name].iloc[0]
        summ.append({"model": name, "profile": PROFILE[name],
                     "cv_macro_f1_mean": f.macro_f1.mean(), "cv_macro_f1_sd": f.macro_f1.std(ddof=1),
                     "cv_accuracy_mean": f.accuracy.mean(), "cv_accuracy_sd": f.accuracy.std(ddof=1),
                     "val_macro_f1": v.macro_f1, "val_accuracy": v.accuracy})
    summ = pd.DataFrame(summ)
    summ["cv_macro_f1_rank"] = summ.cv_macro_f1_mean.rank(ascending=False, method="min").astype(int)

    # ---- row membership (row_id + role only; no inputs or labels) ----------------------------------
    mem = membership.sort_values("row_id").reset_index(drop=True)
    for stage, (fit_ids, ev_ids) in role.items():
        r = pd.Series("unused", index=mem.row_id)
        r.loc[fit_ids] = "fit"
        r.loc[ev_ids] = "eval"
        mem[stage] = r.to_numpy()
    mem.loc[mem.split == "test", list(role)] = "not_loaded"

    # ---- integrity checks --------------------------------------------------------------------------
    check("every fit: fit/eval rows disjoint, CV rows from train only, validation fit=train eval=val, 0 test rows",
          (fl.fit_eval_overlap == 0).all() and (fl.test_rows_used == 0).all() and fl.fit_rows_all_train.all()
          and fl.loc[fl.stage != "validation", "eval_rows_all_train"].all()
          and fl.loc[fl.stage == "validation", "eval_rows_all_val"].all(), f"{len(fl)} fits")
    check("fold sizes 531/531/531/531/530; each train row is held out in exactly one fold",
          [len(e) for _, _, e in folds] == [531, 531, 531, 531, 530]
          and np.array_equal(np.sort(np.concatenate([e for _, _, e in folds])), tr_ids)
          and all(dev.loc[e, "cv_fold"].eq(k).all() for k, _, e in folds))
    check("every pipeline received exactly the 24 raw inputs, in the fixed order",
          (fl.raw_inputs_seen == ";".join(FEATURES)).all() and (fl.n_raw_inputs == 24).all())
    check("transformed columns come only from the 24 inputs; estimator width == transformed width",
          fl.model_columns_from_24_inputs.all() and (fl.clf_n_features_in == fl.n_model_columns).all(),
          dict(fl.groupby("stage").n_model_columns.first()))
    check("imputation (median / most frequent) and one-hot categories learned from each fit's rows",
          fl.num_median_from_fit_rows.all() and fl.nom_mode_from_fit_rows.all()
          and fl.bin_mode_from_fit_rows.all() and fl.onehot_categories_from_fit_rows.all())
    lr = fl[fl.model == "logreg_ref"]
    check("LR scaler: n_samples_seen, mean and variance from each fit's rows; tree pipelines have no scaler",
          (lr.scaler_rows_seen == lr.n_fit).all() and lr.scaler_mean_from_fit_rows.all()
          and lr.scaler_var_from_fit_rows.all()
          and fl.loc[fl.model != "logreg_ref", "scaler_rows_seen"].isna().all())
    dt = fl[fl.model == "decision_tree"]
    gb = fl[fl.model == "gradient_boosting"]
    check("decision tree root saw all fit rows; gradient boosting prior == fit-label frequencies",
          (dt.root_samples == dt.n_fit).all() and gb.init_prior_matches_fit_labels.astype(bool).all())
    check("LR: no convergence warning in any fit", (lr.convergence_warnings == 0).all(),
          f"max n_iter={int(lr.lr_n_iter.max())}")
    check("model.classes_ cover CLASS_ORDER; probabilities re-ordered; rows sum to 1; argmax == prediction",
          all(set(c.split(";")) == set(CLASSES) for c in fl.model_classes)
          and fl.proba_rows_sum_to_1.all() and fl.pred_equals_argmax_proba.all())

    # write predictions first, then re-read them for the reproduction checks
    oof.to_csv(out / "q4a_oof_predictions.csv", index=False, float_format="%.17g")
    vpred.to_csv(out / "q4a_validation_predictions.csv", index=False, float_format="%.17g")
    oof_r = pd.read_csv(out / "q4a_oof_predictions.csv", float_precision="round_trip")
    vp_r = pd.read_csv(out / "q4a_validation_predictions.csv", float_precision="round_trip")
    check("OOF file: 2,654 unique train rows per model, cv_fold and y_true match the split file",
          all(len(g) == 2654 and g.row_id.is_unique and set(g.row_id) == set(tr_ids) for _, g in oof_r.groupby("model"))
          and (oof_r.cv_fold.to_numpy() == dev.loc[oof_r.row_id, "cv_fold"].to_numpy()).all()
          and (oof_r.y_true.to_numpy() == dev.loc[oof_r.row_id, C.TARGET].to_numpy()).all())
    check("validation file: the same 885 validation rows per model, y_true matches the split file",
          all(len(g) == 885 and np.array_equal(g.row_id.to_numpy(), va_ids) for _, g in vp_r.groupby("model"))
          and (vp_r.y_true.to_numpy() == dev.loc[vp_r.row_id, C.TARGET].to_numpy()).all())
    check("no final-test row_id in any prediction or membership role",
          not (set(oof_r.row_id) | set(vp_r.row_id)) & test_ids
          and (mem.loc[mem.split == "test", list(role)] == "not_loaded").all().all())
    re_f = (oof_r.groupby(["model", "cv_fold"])
            .apply(lambda g: pd.Series(scores(g.y_true, g.y_pred)), include_groups=False).reset_index())
    m = folds_df.merge(re_f, left_on=["model", "fold"], right_on=["model", "cv_fold"], suffixes=("", "_re"))
    re_v = vp_r.groupby("model").apply(lambda g: pd.Series(scores(g.y_true, g.y_pred)),
                                       include_groups=False).reindex(MODELS)
    check("fold and validation scores reproduce from the saved prediction files",
          len(m) == 25 and np.allclose(m.macro_f1, m.macro_f1_re, atol=1e-12)
          and np.allclose(m.accuracy, m.accuracy_re, atol=1e-12)
          and np.allclose(re_v.macro_f1, val_df.macro_f1, atol=1e-12)
          and np.allclose(re_v.accuracy, val_df.accuracy, atol=1e-12))
    sd_ok = all(np.isclose(folds_df[folds_df.model == n].macro_f1.std(ddof=1),
                           summ.set_index("model").at[n, "cv_macro_f1_sd"]) for n in MODELS)
    check("summary mean / sample SD (ddof=1) reproduce from the fold table", sd_ok)
    q2b = pd.read_csv(Q2B_OOF, usecols=["row_id", "fold", LR_REF_ID]).sort_values("row_id")
    lo = oof_r[oof_r.model == "logreg_ref"].sort_values("row_id")
    check("LR reference OOF predictions == saved Q2(b) OOF predictions of lr_C0.1_cwbalanced",
          np.array_equal(lo.row_id, q2b.row_id) and np.array_equal(lo.cv_fold, q2b.fold)
          and (lo.y_pred.to_numpy() == q2b[LR_REF_ID].to_numpy()).all())
    q2c = pd.read_csv(Q2C_PRED, float_precision="round_trip").sort_values("row_id")
    lv = vp_r[vp_r.model == "logreg_ref"].sort_values("row_id")
    pcols = [f"p_{c}" for c in CLASSES]
    check("LR reference validation predictions/probabilities == saved Q2(c) logreg predictions",
          np.array_equal(lv.row_id, q2c.row_id) and (lv.y_pred.to_numpy() == q2c.y_pred.to_numpy()).all()
          and np.allclose(lv[pcols].to_numpy(), q2c[pcols].to_numpy(), atol=1e-12),
          f"max |dp|={np.abs(lv[pcols].to_numpy() - q2c[pcols].to_numpy()).max():.2e}")

    # ---- settings and input list -------------------------------------------------------------------
    settings = []
    for name in MODELS:
        clf = make_model(name).named_steps["clf"]
        for p, v in sorted(clf.get_params(deep=False).items()):
            settings.append({"model": name, "profile": PROFILE[name], "estimator": type(clf).__name__,
                             "param": p, "value": repr(v),
                             "set_explicitly": p == "random_state" or (name == "logreg_ref" and p in
                                                                       ("C", "class_weight", "solver", "max_iter"))})
    settings = pd.DataFrame(settings)
    tier = {**{c: "enrollment" for c in C.TIER_ENROLLMENT}, **{c: "1st_semester" for c in C.TIER_SEM1}}
    block = {c: b for b, cols in BLOCKS.items() for c in cols}
    inputs = pd.DataFrame([{"column": c, "used": True, "availability": tier[c], "block": block[c], "reason": ""}
                           for c in FEATURES]
                          + [{"column": c, "used": False, "availability": "", "block": "", "reason": r}
                             for c, r in EXCLUDED])

    # ---- write -------------------------------------------------------------------------------------
    folds_df.to_csv(out / "q4a_fold_scores.csv", index=False)
    summ.to_csv(out / "q4a_summary.csv", index=False)
    val_df.to_csv(out / "q4a_validation_scores.csv", index=False)
    settings.to_csv(out / "q4a_settings.csv", index=False)
    inputs.to_csv(out / "q4a_input_columns.csv", index=False)
    mem.to_csv(out / "q4a_row_membership.csv", index=False)
    fl.to_csv(out / "q4a_fit_log.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "q4a_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q4(a) tree/ensemble classifiers at starting settings + Q2 reference LR",
        "command": "python scripts/q4a_baselines.py" + ("" if out == C.OUT_DIR / "q4a" else f" --out-dir {out}"),
        "models": {n: {"profile": PROFILE[n], "estimator": type(make_model(n).named_steps["clf"]).__name__}
                   for n in MODELS},
        "inputs": FEATURES,
        "cv": "5 saved stratified folds of the 2,654 train rows; fresh pipeline per fold and model",
        "validation": "pipeline fit on the 2,654 train rows; 885 validation rows transform + predict only",
        "final_test": "test rows dropped after loading; not used (reserved for Q5)",
        "metrics": "Macro-F1, Accuracy (CLASS_ORDER, zero_division=0); fold mean and sample SD (ddof=1)",
        "summary": summ.to_dict("records"),
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"student_splits.csv": D.sha256_file(C.SPLIT_DIR / "student_splits.csv"),
                          "q2b_selected.json": D.sha256_file(SELECTED)},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(out / "q4a_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 200)
    print("\n", summ.round(4).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
