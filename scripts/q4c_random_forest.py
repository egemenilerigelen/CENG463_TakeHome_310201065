"""Q4(c) Random Forest: n_estimators x max_depth x max_features on the 5 saved train folds,
then separate validation for the Q4(a) starting setting and the selected setting, and a
tree-error correlation comparison of max_features='sqrt' vs 1.0.

Grid (36 candidates x 5 folds = 180 CV fits):
    n_estimators   50, 100, 200
    max_depth      6, 12, 20, None
    max_features   'log2', 'sqrt', 1.0      (of the one-hot-expanded tree-profile columns)
bootstrap=True, max_samples=None, class_weight=None, n_jobs=1, random_state=463; every
other parameter at the RandomForestClassifier default (as in Q4(a)). Every fit builds a new
Pipeline (make_preprocessor("tree") -> RandomForestClassifier), so imputation and one-hot
categories are learned on that fit's rows only.

Stage 1 (grid). Only the 2,654 train rows are parsed from the raw archive (24 inputs +
Target). From the membership file row_id/split/cv_fold are read for all rows and Target
only on train lines. Selection: highest mean CV Macro-F1; within 1e-12 of the best: fewer
trees, shallower max_depth (None last), fewer columns (log2, sqrt, 1.0). The selection is
written to q4c_selection_frozen.json before any validation line is parsed.

Stage 2 (validation). The 885 validation rows are then parsed (24 inputs + Target only).
The starting setting 100/None/sqrt and the selected setting are fit on the 2,654 train
rows and only predict the validation rows. The starting model's validation predictions and
probabilities are compared with Q4(a). Final-test lines are never parsed in either stage.

Stage 3 (tree diversity). With the selected n_estimators and max_depth, max_features='sqrt'
and 1.0 are fit on the train rows; each tree's error indicator (wrong = 1) on the same
validation rows gives the mean pairwise Pearson error correlation (pairs with a constant
error vector excluded and counted), the mean single-tree accuracy and the forest scores.

Timing (Q4(e)), Q4(d) and the final test (Q5) are out of scope.

Usage: python scripts/q4c_random_forest.py [--out-dir DIR]   (default: outputs/q4c)
Exit status 1 if any check fails.
"""
import argparse
import io
import itertools
import json
import math
import platform
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ceng463 import config as C  # noqa: E402
from ceng463 import data as D  # noqa: E402
from ceng463.preprocess import feature_blocks, make_preprocessor  # noqa: E402

FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)
CLASSES = list(C.CLASS_ORDER)
ALLOWED = set(FEATURES) | {C.TARGET}
SPLITS = C.SPLIT_DIR / "student_splits.csv"
Q4A = C.OUT_DIR / "q4a"

N_EST = [50, 100, 200]
DEPTHS = [6, 12, 20, None]
MAXF = ["log2", "sqrt", 1.0]
TIE_TOL = 1e-12
BASELINE = {"n_estimators": 100, "max_depth": None, "max_features": "sqrt"}
AXES = ["n_estimators", "max_depth", "max_features"]
FIXED = {"bootstrap": True, "max_samples": None, "class_weight": None, "n_jobs": 1, "random_state": C.SEED}
EXCLUDED = C.TIER_SEM2 + C.TIER_AMBIGUOUS + ["row_id", "split", "cv_fold"]

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def lab(v):
    """Printable / CSV label of a setting value (None -> 'None', 1.0 -> '1.0')."""
    return "None" if v is None else ("1.0" if isinstance(v, float) else v)


def cand_id(c):
    return f"rf_n{c['n_estimators']}_d{lab(c['max_depth'])}_mf{lab(c['max_features'])}"


def depth_key(d):
    return math.inf if d in (None, "None") else int(d)


def mf_key(m):
    return {"log2": 0, "sqrt": 1, "1.0": 2, 1.0: 2}[m]


def grid():
    cands = []
    for n, d, m in itertools.product(N_EST, DEPTHS, MAXF):
        c = {"n_estimators": n, "max_depth": d, "max_features": m}
        cands.append({"candidate_id": cand_id(c), "grid_order": len(cands), **c})
    return cands


def make_model(c):
    return Pipeline([("prep", make_preprocessor("tree", FEATURES)),
                     ("clf", RandomForestClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"],
                                                    max_features=c["max_features"], **FIXED))])


def expected_max_features(m, width):
    if m == "log2":
        return max(1, int(math.log2(width)))
    if m == "sqrt":
        return max(1, int(math.sqrt(width)))
    return max(1, int(m * width))


# ---- data: selected split rows and allowed columns only ---------------------------------------------
def read_raw():
    src = C.SOURCES["student"]
    path = C.RAW_DIR / src["zip_name"]
    digest = D.sha256_file(path)
    if digest != src["zip_sha256"]:
        raise ValueError(f"{path.name}: sha256 {digest} != pinned")
    with zipfile.ZipFile(path) as zf:
        return zf.read(src["member"]), digest


def parse_split(raw, mem, split):
    """Parse only the lines of one split (24 inputs + Target); return frame + membership-file labels."""
    ids = np.sort(mem.loc[mem.split == split, "row_id"].to_numpy())
    keep = set(ids.tolist())
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig",
                     usecols=lambda col: col.strip() in ALLOWED,
                     skiprows=lambda i: i > 0 and (i - 1) not in keep)
    df.columns = [c.strip() for c in df.columns]
    if len(df) != len(ids):
        raise ValueError(f"{split}: parsed {len(df)} rows, expected {len(ids)}")
    df.insert(0, "row_id", ids)
    df = df.merge(mem[["row_id", "cv_fold"]], on="row_id", how="left", validate="one_to_one")
    pos = set(np.flatnonzero(mem.split.to_numpy() == split))
    mlab = pd.read_csv(SPLITS, usecols=["row_id", "Target"], skiprows=lambda i: i > 0 and (i - 1) not in pos)
    return df.set_index("row_id", drop=False), mlab.set_index("row_id")["Target"]


def scores(y, pred):
    return {"macro_f1": f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0),
            "accuracy": accuracy_score(y, pred)}


def mode_min(s):
    return s.mode().min()


def fold_reference_stats(Xfit):
    return {"median": Xfit[BLOCKS["numeric"]].median().to_numpy(),
            "nom_mode": [mode_min(Xfit[c]) for c in BLOCKS["nominal"]],
            "nom_cats": [np.sort(Xfit[c].fillna(mode_min(Xfit[c])).unique()) for c in BLOCKS["nominal"]],
            "bin_mode": [mode_min(Xfit[c]) for c in BLOCKS["binary"]]}


def prep_learned_from(prep, ref):
    num = prep.named_transformers_["num"].named_steps["impute"].statistics_
    nom = prep.named_transformers_["nom"]
    binp = prep.named_transformers_["bin"].named_steps["impute"].statistics_
    return (np.allclose(num, ref["median"])
            and all(a == b for a, b in zip(nom.named_steps["impute"].statistics_, ref["nom_mode"]))
            and all(np.array_equal(a, b) for a, b in zip(nom.named_steps["onehot"].categories_, ref["nom_cats"]))
            and all(a == b for a, b in zip(binp, ref["bin_mode"])))


def fit_predict(c, Xf, yf, Xe):
    """Fresh pipeline fit on (Xf, yf); returns model, fit-row prediction, eval prediction, eval proba (CLASSES order)."""
    model = make_model(c)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        model.fit(Xf, yf)
        pf = model.predict(Xf)
        pe = model.predict(Xe)
        pr = model.predict_proba(Xe)
    clf = model.named_steps["clf"]
    order = [list(clf.classes_).index(cl) for cl in CLASSES]
    return model, pf, pe, pr[:, order], len(w)


def forest_stats(model):
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    est = clf.estimators_
    mf = [int(e.max_features_) for e in est]
    return {"n_trees": len(est), "tree_depth_mean": float(np.mean([e.get_depth() for e in est])),
            "tree_depth_max": int(max(e.get_depth() for e in est)),
            "tree_leaves_mean": float(np.mean([e.get_n_leaves() for e in est])),
            "n_model_columns": int(clf.n_features_in_), "max_features_columns": mf[0],
            "max_features_same_all_trees": len(set(mf)) == 1,
            "n_raw_inputs": len(prep.feature_names_in_),
            "raw_inputs_fixed_order": list(prep.feature_names_in_) == FEATURES,
            "classes_cover_order": set(clf.classes_) == set(CLASSES)}


def tree_errors(model, Xe, ye):
    """Per-tree wrong-prediction indicators on Xe, tree class indices mapped through forest.classes_."""
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    Xt = prep.transform(Xe)
    fc = np.asarray(clf.classes_)
    preds, probas, mapping_ok = [], [], True
    for e in clf.estimators_:
        mapping_ok &= np.array_equal(e.classes_, np.arange(len(fc)))
        p = e.predict_proba(Xt)
        probas.append(p)
        preds.append(fc[e.predict(Xt).astype(int)])
    P = np.array(preds)
    E = (P != np.asarray(ye)[None, :]).astype(int)
    mean_proba_ok = np.allclose(np.mean(probas, axis=0), clf.predict_proba(Xt))
    return P, E, bool(mapping_ok), bool(mean_proba_ok)


def error_correlation(E):
    T = E.shape[0]
    sd = E.std(axis=1)
    nc = np.flatnonzero(sd > 0)
    n_pairs = T * (T - 1) // 2
    R = np.corrcoef(E[nc]) if len(nc) > 1 else np.empty((0, 0))
    iu = np.triu_indices(len(nc), 1)
    r = R[iu] if len(nc) > 1 else np.array([])
    D_ = (E[:, None, :] != E[None, :, :]).mean(axis=2)          # error-indicator disagreement
    iu_all = np.triu_indices(T, 1)
    return {"n_trees": T, "n_pairs": n_pairs, "n_constant_error_trees": int(T - len(nc)),
            "n_pairs_excluded_constant": int(n_pairs - len(r)), "n_pairs_used": int(len(r)),
            "mean_pairwise_error_corr": float(r.mean()) if len(r) else float("nan"),
            "median_pairwise_error_corr": float(np.median(r)) if len(r) else float("nan"),
            "sd_pairwise_error_corr": float(r.std(ddof=1)) if len(r) > 1 else float("nan"),
            "min_pairwise_error_corr": float(r.min()) if len(r) else float("nan"),
            "max_pairwise_error_corr": float(r.max()) if len(r) else float("nan"),
            "mean_pairwise_error_disagreement": float(D_[iu_all].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q4c", help="output directory (default: outputs/q4c)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)
    command = "python scripts/q4c_random_forest.py" + ("" if out == C.OUT_DIR / "q4c" else f" --out-dir {out}")

    # =================================== stage 1: grid on train rows ===================================
    mem = pd.read_csv(SPLITS, usecols=["row_id", "split", "cv_fold"])
    raw, raw_sha = read_raw()
    parsed_splits = []
    tr, tr_lab = parse_split(raw, mem, "train")
    parsed_splits.append("train")
    train_ids = tr.row_id.to_numpy()
    non_train = set(mem.loc[mem.split != "train", "row_id"])
    test_ids = set(mem.loc[mem.split == "test", "row_id"])
    n_lines = raw.count(b"\n")
    check("raw archive hash pinned; one line per record (4,424 + header)", n_lines == 4425, f"lines={n_lines}")
    check("grid frame = the 2,654 train rows only; columns = 24 inputs + Target (+ row_id, cv_fold)",
          len(tr) == 2654 and not set(tr.row_id) & non_train
          and set(tr.columns) == ALLOWED | {"row_id", "cv_fold"} and tr.cv_fold.between(0, 4).all())
    check("raw train labels == membership-file train labels (only train lines parsed)",
          len(tr_lab) == 2654 and (tr_lab.reindex(tr.row_id).to_numpy() == tr[C.TARGET].to_numpy()).all())
    check("no excluded field (2nd semester, ambiguous-time, row_id, split, cv_fold, Target) is a model input",
          not (set(EXCLUDED) | {C.TARGET}) & set(FEATURES) and len(FEATURES) == 24
          and FEATURES == C.TIER_ENROLLMENT + C.TIER_SEM1)

    X, y = tr[FEATURES], tr[C.TARGET]
    cands = grid()
    folds = list(D.student_train_folds(tr.assign(split="train")))
    check("5 folds: sizes 531/531/531/531/530, every train row held out once, fit/eval disjoint",
          [len(e) for _, _, e in folds] == [531, 531, 531, 531, 530]
          and np.array_equal(np.sort(np.concatenate([e for _, _, e in folds])), np.sort(train_ids))
          and all(not set(f) & set(e) for _, f, e in folds))

    fold_rows, oof = [], {}
    for k, fit_ids, ev_ids in folds:
        Xf, yf, Xe, ye = X.loc[fit_ids], y.loc[fit_ids], X.loc[ev_ids], y.loc[ev_ids].to_numpy()
        ref = fold_reference_stats(Xf)
        for c in cands:
            model, pf, pe, pr, nw = fit_predict(c, Xf, yf, Xe)
            fs = forest_stats(model)
            sf, se = scores(yf.to_numpy(), pf), scores(ye, pe)
            fold_rows.append({
                "candidate_id": c["candidate_id"], "grid_order": c["grid_order"], "fold": k,
                "n_estimators": c["n_estimators"], "max_depth": lab(c["max_depth"]),
                "max_features": lab(c["max_features"]), "n_fit": len(fit_ids), "n_eval": len(ev_ids),
                "fit_macro_f1": sf["macro_f1"], "fit_accuracy": sf["accuracy"],
                "cv_macro_f1": se["macro_f1"], "cv_accuracy": se["accuracy"],
                **fs, "max_features_expected": expected_max_features(c["max_features"], fs["n_model_columns"]),
                "fit_eval_overlap": len(set(fit_ids) & set(ev_ids)),
                "rows_outside_train": len((set(fit_ids) | set(ev_ids)) - set(train_ids)),
                "prep_learned_from_fit_rows": prep_learned_from(model.named_steps["prep"], ref),
                "pred_equals_argmax_proba": bool(np.array_equal(np.array(CLASSES)[pr.argmax(1)], pe)),
                "n_warnings": nw})
            oof.setdefault(c["candidate_id"], {})[k] = (ev_ids, pe, pr)
        print(f"fold {k}: {len(cands)} candidates done")
    fold_df = pd.DataFrame(fold_rows)

    keys = ["candidate_id", "grid_order"] + AXES
    g = fold_df.groupby("candidate_id", sort=False)
    summ = pd.DataFrame([{**{kk: c[kk] for kk in keys}, "max_depth": lab(c["max_depth"]),
                          "max_features": lab(c["max_features"]),
                          "cv_macro_f1_mean": gg.cv_macro_f1.mean(), "cv_macro_f1_sd": gg.cv_macro_f1.std(ddof=1),
                          "cv_accuracy_mean": gg.cv_accuracy.mean(), "cv_accuracy_sd": gg.cv_accuracy.std(ddof=1),
                          "fit_macro_f1_mean": gg.fit_macro_f1.mean(), "fit_accuracy_mean": gg.fit_accuracy.mean(),
                          "fit_minus_cv_macro_f1": gg.fit_macro_f1.mean() - gg.cv_macro_f1.mean(),
                          "fit_minus_cv_accuracy": gg.fit_accuracy.mean() - gg.cv_accuracy.mean(),
                          "tree_depth_mean": gg.tree_depth_mean.mean(), "tree_leaves_mean": gg.tree_leaves_mean.mean(),
                          "n_model_columns": int(gg.n_model_columns.iloc[0]),
                          "n_model_columns_all_folds": ";".join(map(str, gg.n_model_columns)),
                          "max_features_columns": ";".join(map(str, gg.max_features_columns)),
                          "n_folds": len(gg)}
                         for c in cands for gg in [g.get_group(c["candidate_id"])]])
    summ["cv_macro_f1_rank"] = summ.cv_macro_f1_mean.rank(ascending=False, method="min").astype(int)

    best = summ.cv_macro_f1_mean.max()
    tied = summ[summ.cv_macro_f1_mean >= best - TIE_TOL].copy()
    tied["_dk"] = tied.max_depth.apply(depth_key)
    tied["_mk"] = tied.max_features.apply(mf_key)
    tied = tied.sort_values(["n_estimators", "_dk", "_mk"])
    sel = tied.iloc[0]
    sel_id = sel.candidate_id
    second = summ[summ.cv_macro_f1_mean < best - TIE_TOL].cv_macro_f1_mean.max()
    sel_c = next(c for c in cands if c["candidate_id"] == sel_id)
    base_id = cand_id(BASELINE)
    base_c = next(c for c in cands if c["candidate_id"] == base_id)

    # ---- axis comparisons: other two settings and fold fixed; reference level = Q4(a) default ----------
    ref_level = {"n_estimators": 100, "max_depth": "None", "max_features": "sqrt"}
    ax_rows = []
    for ax in AXES:
        others = [a for a in AXES if a != ax]
        for key, grp in fold_df.groupby(others + ["fold"], sort=False):
            refr = grp[grp[ax] == ref_level[ax]].iloc[0]
            for _, r in grp.iterrows():
                ax_rows.append({"axis": ax, others[0]: key[0], others[1]: key[1], "fold": key[2],
                                "level": r[ax], "reference_level": ref_level[ax],
                                "cv_macro_f1": r.cv_macro_f1, "fit_macro_f1": r.fit_macro_f1,
                                "cv_accuracy": r.cv_accuracy,
                                "diff_cv_macro_f1_vs_ref": r.cv_macro_f1 - refr.cv_macro_f1,
                                "diff_fit_macro_f1_vs_ref": r.fit_macro_f1 - refr.fit_macro_f1,
                                "diff_cv_accuracy_vs_ref": r.cv_accuracy - refr.cv_accuracy})
    ax_df = pd.DataFrame(ax_rows)
    ax_sum = (ax_df.groupby(["axis", "level"], sort=False)
              .agg(n_pairs=("diff_cv_macro_f1_vs_ref", "size"),
                   cv_macro_f1_mean=("cv_macro_f1", "mean"), fit_macro_f1_mean=("fit_macro_f1", "mean"),
                   diff_cv_macro_f1_mean=("diff_cv_macro_f1_vs_ref", "mean"),
                   diff_cv_macro_f1_median=("diff_cv_macro_f1_vs_ref", "median"),
                   pairs_higher=("diff_cv_macro_f1_vs_ref", lambda s: int((s > 0).sum())),
                   pairs_equal=("diff_cv_macro_f1_vs_ref", lambda s: int((s == 0).sum())),
                   pairs_lower=("diff_cv_macro_f1_vs_ref", lambda s: int((s < 0).sum())),
                   diff_fit_macro_f1_mean=("diff_fit_macro_f1_vs_ref", "mean"),
                   diff_cv_accuracy_mean=("diff_cv_accuracy_vs_ref", "mean"))
              .reset_index())
    ax_sum.insert(2, "reference_level", ax_sum.axis.map(ref_level))

    # ---- fit-CV slices through the selected setting (other two fixed at selected values) ----------------
    sl_rows = []
    for ax in AXES:
        others = [a for a in AXES if a != ax]
        s = summ[(summ[others[0]] == sel[others[0]]) & (summ[others[1]] == sel[others[1]])]
        for _, r in s.iterrows():
            sl_rows.append({"axis": ax, **{f"fixed_{a}": ("varies" if a == ax else str(sel[a])) for a in AXES},
                            "level": str(r[ax]), "candidate_id": r.candidate_id, "is_selected": r.candidate_id == sel_id,
                            "fit_macro_f1_mean": r.fit_macro_f1_mean, "cv_macro_f1_mean": r.cv_macro_f1_mean,
                            "cv_macro_f1_sd": r.cv_macro_f1_sd, "fit_minus_cv_macro_f1": r.fit_minus_cv_macro_f1,
                            "fit_accuracy_mean": r.fit_accuracy_mean, "cv_accuracy_mean": r.cv_accuracy_mean,
                            "tree_depth_mean": r.tree_depth_mean, "tree_leaves_mean": r.tree_leaves_mean})
    slices = pd.DataFrame(sl_rows)

    def oof_table(cid):
        rows = []
        for k in range(C.N_FOLDS):
            ids, pe, P = oof[cid][k]
            rows.append(pd.DataFrame({"candidate_id": cid, "row_id": ids, "cv_fold": k,
                                      "y_true": y.loc[ids].to_numpy(), "y_pred": pe,
                                      **{f"p_{cl}": P[:, j] for j, cl in enumerate(CLASSES)}}))
        return pd.concat(rows).sort_values("row_id").reset_index(drop=True)
    oof_out = pd.concat([oof_table(base_id)] + ([oof_table(sel_id)] if sel_id != base_id else []))

    # ---- stage-1 checks ---------------------------------------------------------------------------------
    check("36 candidates x 5 folds = 180 fits; every candidate uses the same 5 evaluation sets",
          len(fold_df) == 180 and (summ.n_folds == 5).all()
          and all(np.array_equal(oof[c["candidate_id"]][k][0], folds[k][2]) for c in cands for k in range(5)))
    check("every fit: fit/eval disjoint, 0 rows outside train",
          (fold_df.fit_eval_overlap == 0).all() and (fold_df.rows_outside_train == 0).all())
    check("every pipeline saw exactly the 24 raw inputs in fixed order",
          (fold_df.n_raw_inputs == 24).all() and fold_df.raw_inputs_fixed_order.all())
    check("imputation statistics and one-hot categories learned from each fit's rows (180/180)",
          fold_df.prep_learned_from_fit_rows.all())
    check("realised max_features columns == rule on the one-hot width, identical in every tree",
          (fold_df.max_features_columns == fold_df.max_features_expected).all()
          and fold_df.max_features_same_all_trees.all(),
          dict(fold_df.groupby(["fold", "max_features"]).max_features_columns.first().unstack().iloc[0]))
    check("tree count == n_estimators; realised tree depth <= max_depth",
          (fold_df.n_trees == fold_df.n_estimators).all()
          and (fold_df.tree_depth_max <= fold_df.max_depth.apply(depth_key)).all())
    check("classes cover CLASS_ORDER; prediction == argmax of re-ordered probabilities; no warnings",
          fold_df.classes_cover_order.all() and fold_df.pred_equals_argmax_proba.all()
          and (fold_df.n_warnings == 0).all())
    q4a_oof = pd.read_csv(Q4A / "q4a_oof_predictions.csv", float_precision="round_trip")
    q4a_oof = q4a_oof[q4a_oof.model == "random_forest"].sort_values("row_id")
    bo = oof_table(base_id)
    pc = [f"p_{cl}" for cl in CLASSES]
    check("100/None/sqrt reproduces Q4(a) random-forest OOF classes and probabilities exactly",
          np.array_equal(bo.row_id, q4a_oof.row_id) and np.array_equal(bo.cv_fold, q4a_oof.cv_fold)
          and (bo.y_pred.to_numpy() == q4a_oof.y_pred.to_numpy()).all()
          and np.array_equal(bo[pc].to_numpy(), q4a_oof[pc].to_numpy()))
    q4a_f = pd.read_csv(Q4A / "q4a_fold_scores.csv")
    q4a_f = q4a_f[q4a_f.model == "random_forest"].sort_values("fold")
    bf = fold_df[fold_df.candidate_id == base_id].sort_values("fold")
    check("100/None/sqrt fold Macro-F1 / Accuracy == Q4(a) random-forest fold scores (exact)",
          np.array_equal(bf.cv_macro_f1.to_numpy(), q4a_f.macro_f1.to_numpy())
          and np.array_equal(bf.cv_accuracy.to_numpy(), q4a_f.accuracy.to_numpy()))
    check("selection: best mean CV Macro-F1 with the documented tie order",
          sel.cv_macro_f1_mean == best, f"{sel_id} mean={best:.6f} ties={len(tied)} gap_to_next={best - second:.6f}")
    n_levels = {"n_estimators": len(N_EST), "max_depth": len(DEPTHS), "max_features": len(MAXF)}
    check("axis comparisons: every level paired on all (other two settings, fold) cells (60/45/60); "
          "reference diffs are 0",
          (ax_sum.n_pairs == ax_sum.axis.map(lambda a: 180 // n_levels[a])).all() and len(ax_df) == 3 * 180
          and (ax_df[ax_df.level.astype(str) == ax_df.reference_level.astype(str)].diff_cv_macro_f1_vs_ref == 0).all())

    fold_df.to_csv(out / "q4c_fold_scores.csv", index=False)
    summ.to_csv(out / "q4c_grid_summary.csv", index=False)
    ax_df.to_csv(out / "q4c_axis_paired_folds.csv", index=False)
    ax_sum.to_csv(out / "q4c_axis_paired_summary.csv", index=False)
    slices.to_csv(out / "q4c_fit_cv_slices.csv", index=False)
    oof_out.to_csv(out / "q4c_oof_predictions.csv", index=False, float_format="%.17g")
    oo = pd.read_csv(out / "q4c_oof_predictions.csv", float_precision="round_trip")
    re_ok = True
    for cid in oo.candidate_id.unique():
        so = oo[oo.candidate_id == cid]
        re_f = so.groupby("cv_fold").apply(lambda q: pd.Series(scores(q.y_true, q.y_pred)), include_groups=False)
        sf = fold_df[fold_df.candidate_id == cid].set_index("fold").sort_index()
        sr = summ.set_index("candidate_id").loc[cid]
        re_ok &= (len(so) == 2654 and so.row_id.is_unique and set(so.row_id) == set(train_ids)
                  and np.allclose(re_f.macro_f1.to_numpy(), sf.cv_macro_f1.to_numpy(), atol=1e-12)
                  and np.allclose(re_f.accuracy.to_numpy(), sf.cv_accuracy.to_numpy(), atol=1e-12)
                  and np.isclose(re_f.macro_f1.mean(), sr.cv_macro_f1_mean, atol=1e-12)
                  and np.isclose(re_f.macro_f1.std(ddof=1), sr.cv_macro_f1_sd, atol=1e-12))
    check("baseline + selected: 2,654 unique OOF rows; fold scores and mean/SD recomputed from the saved OOF file",
          re_ok)
    re_s = fold_df.groupby("candidate_id").cv_macro_f1.agg(["mean", lambda s: s.std(ddof=1)])
    re_s.columns = ["m", "s"]
    sm = summ.set_index("candidate_id")
    check("grid summary mean / sample SD reproduce from the fold table (36 candidates)",
          np.allclose(re_s.loc[sm.index, "m"], sm.cv_macro_f1_mean)
          and np.allclose(re_s.loc[sm.index, "s"], sm.cv_macro_f1_sd))

    def rec(r):
        return {"candidate_id": r.candidate_id, "n_estimators": int(r.n_estimators),
                "max_depth": None if r.max_depth == "None" else int(r.max_depth),
                "max_features": 1.0 if r.max_features == "1.0" else r.max_features,
                "max_features_columns_per_fold": r.max_features_columns, "n_model_columns": int(r.n_model_columns),
                "cv_macro_f1_mean": float(r.cv_macro_f1_mean), "cv_macro_f1_sd": float(r.cv_macro_f1_sd),
                "cv_accuracy_mean": float(r.cv_accuracy_mean), "cv_accuracy_sd": float(r.cv_accuracy_sd),
                "fit_macro_f1_mean": float(r.fit_macro_f1_mean), "fit_accuracy_mean": float(r.fit_accuracy_mean),
                "tree_depth_mean": float(r.tree_depth_mean), "tree_leaves_mean": float(r.tree_leaves_mean)}
    frozen = {
        "question": "Q4(c) Random Forest grid on the 5 saved train folds (frozen before validation)",
        "command": command,
        "grid": {"n_estimators": N_EST, "max_depth": DEPTHS, "max_features": MAXF,
                 "fixed": FIXED | {"other": "RandomForestClassifier defaults"}},
        "n_candidates": len(cands), "n_fits": len(fold_df),
        "selection_rule": "highest mean CV Macro-F1; within 1e-12 of the best: fewer trees, shallower max_depth "
                          "(None last), fewer columns (log2, sqrt, 1.0)",
        "selected": rec(sel), "n_within_tol_of_best": int(len(tied)), "tied_candidates": tied.candidate_id.tolist(),
        "gap_to_next_best": float(best - second),
        "baseline_q4a": rec(summ[summ.candidate_id == base_id].iloc[0]),
        "splits_parsed_so_far": list(parsed_splits),
    }
    with open(out / "q4c_selection_frozen.json", "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    frozen_sha = D.sha256_file(out / "q4c_selection_frozen.json")
    print(f"\nselection frozen: {sel_id}")

    # =============================== stage 2: separate validation ======================================
    va, va_lab = parse_split(raw, mem, "val")
    parsed_splits.append("val")
    va_ids = va.row_id.to_numpy()
    check("validation frame = the 885 validation rows only; columns = 24 inputs + Target; raw labels == membership",
          len(va) == 885 and set(va.row_id) == set(mem.loc[mem.split == "val", "row_id"])
          and not set(va.row_id) & set(train_ids) and not set(va.row_id) & test_ids
          and set(va.columns) == ALLOWED | {"row_id", "cv_fold"}
          and (va_lab.reindex(va.row_id).to_numpy() == va[C.TARGET].to_numpy()).all())
    Xv, yv = va[FEATURES], va[C.TARGET].to_numpy()
    ref_tr = fold_reference_stats(X)
    val_models, val_rows, vpred = {}, [], []
    roles = [("baseline", base_c)] + ([("selected", sel_c)] if sel_id != base_id else [])
    for role, c in roles:
        model, pf, pe, pr, nw = fit_predict(c, X, y, Xv)
        val_models[c["candidate_id"]] = (model, pe, pr)
        fs = forest_stats(model)
        sf, se = scores(y.to_numpy(), pf), scores(yv, pe)
        rl = "baseline+selected" if sel_id == base_id else role
        val_rows.append({"role": rl, "candidate_id": c["candidate_id"], **{a: lab(c[a]) for a in AXES},
                         "n_fit": len(X), "n_eval": len(Xv), "fit_macro_f1": sf["macro_f1"],
                         "fit_accuracy": sf["accuracy"], "val_macro_f1": se["macro_f1"], "val_accuracy": se["accuracy"],
                         "fit_minus_val_macro_f1": sf["macro_f1"] - se["macro_f1"],
                         **{kk: fs[kk] for kk in ("tree_depth_mean", "tree_leaves_mean", "n_model_columns",
                                                  "max_features_columns")},
                         "prep_learned_from_train_rows": prep_learned_from(model.named_steps["prep"], ref_tr),
                         "n_warnings": nw})
        vpred.append(pd.DataFrame({"role": rl, "candidate_id": c["candidate_id"], "row_id": va_ids, "y_true": yv,
                                   "y_pred": pe, **{f"p_{cl}": pr[:, j] for j, cl in enumerate(CLASSES)}}))
    val_df = pd.DataFrame(val_rows)
    sel_cv = summ.set_index("candidate_id")
    val_df["cv_macro_f1_mean"] = val_df.candidate_id.map(sel_cv.cv_macro_f1_mean)
    val_df["cv_accuracy_mean"] = val_df.candidate_id.map(sel_cv.cv_accuracy_mean)
    vpred = pd.concat(vpred)
    vpred.to_csv(out / "q4c_validation_predictions.csv", index=False, float_format="%.17g")
    val_df.to_csv(out / "q4c_validation_scores.csv", index=False)

    q4a_v = pd.read_csv(Q4A / "q4a_validation_predictions.csv", float_precision="round_trip")
    q4a_v = q4a_v[q4a_v.model == "random_forest"].sort_values("row_id")
    bv = vpred[vpred.candidate_id == base_id].sort_values("row_id")
    check("starting model validation classes and probabilities == Q4(a) random forest (exact)",
          np.array_equal(bv.row_id, q4a_v.row_id) and (bv.y_pred.to_numpy() == q4a_v.y_pred.to_numpy()).all()
          and np.array_equal(bv[pc].to_numpy(), q4a_v[pc].to_numpy())
          and (bv.y_true.to_numpy() == q4a_v.y_true.to_numpy()).all())
    q4a_vs = pd.read_csv(Q4A / "q4a_validation_scores.csv").set_index("model").loc["random_forest"]
    vb = val_df[val_df.candidate_id == base_id].iloc[0]
    check("starting model validation Macro-F1 / Accuracy == Q4(a) (exact)",
          vb.val_macro_f1 == q4a_vs.macro_f1 and vb.val_accuracy == q4a_vs.accuracy,
          f"{vb.val_macro_f1:.6f} / {vb.val_accuracy:.6f}")
    vr = pd.read_csv(out / "q4c_validation_predictions.csv", float_precision="round_trip")
    re_v = vr.groupby("candidate_id").apply(lambda q: pd.Series(scores(q.y_true, q.y_pred)), include_groups=False)
    vi = val_df.set_index("candidate_id")
    check("validation fits: 2,654 train rows fit, 885 validation rows predicted only; prep from train rows; "
          "scores recomputed from saved predictions",
          (val_df.n_fit == 2654).all() and (val_df.n_eval == 885).all() and val_df.prep_learned_from_train_rows.all()
          and (val_df.n_warnings == 0).all()
          and np.allclose(re_v.loc[vi.index, "macro_f1"], vi.val_macro_f1, atol=1e-12)
          and np.allclose(re_v.loc[vi.index, "accuracy"], vi.val_accuracy, atol=1e-12))
    check("selection file unchanged after validation", D.sha256_file(out / "q4c_selection_frozen.json") == frozen_sha)

    # =============================== stage 3: tree diversity sqrt vs 1.0 ===============================
    div_rows, tree_rows = [], []
    for m in ["sqrt", 1.0]:
        c = {"n_estimators": sel_c["n_estimators"], "max_depth": sel_c["max_depth"], "max_features": m}
        cid = cand_id(c)
        model, _, pe, pr, nw = fit_predict(c, X, y, Xv)
        if cid in val_models:                                 # same setting already fit in stage 2
            reuse_ok = (np.array_equal(val_models[cid][1], pe) and np.array_equal(val_models[cid][2], pr))
        else:
            reuse_ok = None
        P, E, map_ok, mean_ok = tree_errors(model, Xv, yv)
        fs = forest_stats(model)
        ec = error_correlation(E)
        tacc = 1 - E.mean(axis=1)
        tf1 = [f1_score(yv, P[t], labels=CLASSES, average="macro", zero_division=0) for t in range(len(P))]
        fsc = scores(yv, pe)
        div_rows.append({"candidate_id": cid, **{a: lab(c[a]) for a in AXES},
                         "max_features_columns": fs["max_features_columns"], "n_model_columns": fs["n_model_columns"],
                         "n_val_rows": len(yv), **ec,
                         "mean_tree_accuracy": float(tacc.mean()), "sd_tree_accuracy": float(tacc.std(ddof=1)),
                         "mean_tree_macro_f1": float(np.mean(tf1)),
                         "forest_val_macro_f1": fsc["macro_f1"], "forest_val_accuracy": fsc["accuracy"],
                         "forest_minus_mean_tree_accuracy": fsc["accuracy"] - float(tacc.mean()),
                         "tree_depth_mean": fs["tree_depth_mean"], "tree_leaves_mean": fs["tree_leaves_mean"],
                         "tree_class_index_mapping_ok": map_ok, "mean_tree_proba_equals_forest": mean_ok,
                         "matches_stage2_fit": reuse_ok, "n_warnings": nw})
        est = model.named_steps["clf"].estimators_
        for t in range(len(P)):
            tree_rows.append({"candidate_id": cid, "max_features": lab(m), "tree": t,
                              "val_accuracy": float(tacc[t]), "val_macro_f1": float(tf1[t]),
                              "n_errors": int(E[t].sum()), "constant_error_vector": bool(E[t].std() == 0),
                              "depth": int(est[t].get_depth()), "leaves": int(est[t].get_n_leaves())})
    div = pd.DataFrame(div_rows)
    trees = pd.DataFrame(tree_rows)
    div.to_csv(out / "q4c_tree_correlation.csv", index=False)
    trees.to_csv(out / "q4c_tree_correlation_per_tree.csv", index=False)
    check("diversity fits: tree class indices map to forest classes; mean tree proba == forest proba; "
          "repeated settings reproduce stage-2 predictions",
          div.tree_class_index_mapping_ok.all() and div.mean_tree_proba_equals_forest.all()
          and all(v is None or v for v in div.matches_stage2_fit) and (div.n_warnings == 0).all())
    check("final-test lines never parsed; only train and val split lines parsed",
          parsed_splits == ["train", "val"] and not (set(tr.row_id) | set(va.row_id)) & test_ids)

    n_fail = sum(not c["pass"] for c in checks)
    selection = frozen | {
        "question": "Q4(c) Random Forest grid, separate validation and tree-error correlation",
        "frozen_selection_file_sha256": frozen_sha,
        "splits_parsed": parsed_splits,
        "validation": val_df.to_dict("records"),
        "tree_correlation": div.to_dict("records"),
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"raw_zip": raw_sha, "student_splits.csv": D.sha256_file(SPLITS),
                          **{f: D.sha256_file(Q4A / f) for f in ("q4a_oof_predictions.csv", "q4a_fold_scores.csv",
                                                                 "q4a_validation_predictions.csv",
                                                                 "q4a_validation_scores.csv")}},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    selection.pop("splits_parsed_so_far")
    with open(out / "q4c_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.DataFrame(checks).to_csv(out / "q4c_checks.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["candidate_id", "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "fit_macro_f1_mean",
            "tree_depth_mean", "tree_leaves_mean"]
    print("\nTop 10:\n", summ.sort_values("cv_macro_f1_mean", ascending=False)[cols].head(10).round(4).to_string(index=False))
    print("\nAxis summary:\n", ax_sum.round(4).to_string(index=False))
    print("\nSlices:\n", slices.round(4).to_string(index=False))
    print("\nValidation:\n", val_df.round(4).to_string(index=False))
    print("\nDiversity:\n", div.T.to_string())
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
