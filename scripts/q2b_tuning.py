"""Q2(b) hyperparameter / representation grid on the 5 saved train folds.

64 candidates x 5 folds = 320 fits, all on the 2,654 train rows only (validation
and final test are not used). Every candidate sees the same fit / out-of-fold
rows per fold, and imputation, scaling, encoding, the extra representation step
and the model are fitted inside one Pipeline on the fit rows only. Raw zeros
are kept as values.

    LR   (10)  scaled profile, Q2(a) LR settings;
               C in [0.01, 0.1, 1, 10, 100] x class_weight in [None, "balanced"]
               ("balanced" weights are computed by sklearn from the fit-fold labels)
    GNB  (12)  gnb profile (Q2(a) 10 inputs, median impute);
               var_smoothing in [1e-11 ... 1e-1] x representation in [raw, log1p]
               log1p only on the five 1st-semester count fields, after imputation
    kNN  (42)  scaled profile, Euclidean;
               n_neighbors in [3, 5, 9, 15, 25, 41, 65] x weights in [uniform, distance]
               x block weight w in [0.5, 1, 2] for the nominal + binary blocks.
               w multiplies their contribution to the *squared* distance, so the
               transformed nominal/binary columns are multiplied by sqrt(w); the
               numeric block is not re-weighted. w = 1 is the Q2(a) representation.

Selection: per family, the highest unrounded mean CV Macro-F1; an exact tie goes
to the first candidate in the grid order above. The Majority Dummy reference is
taken from the saved Q2(a) scores.

Usage: python scripts/q2b_tuning.py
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
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_student_with_splits, sha256_file, student_train_folds  # noqa: E402
from ceng463.preprocess import feature_blocks, make_preprocessor  # noqa: E402

OUT = C.OUT_DIR / "q2b"
Q2A = C.OUT_DIR / "q2a"
FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)
NUM_COLS = BLOCKS["numeric"]                       # output order of the "num" transformer
N_NUM = len(NUM_COLS)
COUNT_COLS = [c for c in C.TIER_SEM1 if c != "Curricular units 1st sem (grade)"]
COUNT_IDX = [NUM_COLS.index(c) for c in COUNT_COLS]

LR_BASE = dict(solver="lbfgs", max_iter=2000, random_state=C.SEED)
LR_C = [0.01, 0.1, 1, 10, 100]
LR_CW = [None, "balanced"]
GNB_VS = [1e-11, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1]
GNB_REP = ["raw", "log1p"]
KNN_K = [3, 5, 9, 15, 25, 41, 65]
KNN_W = ["uniform", "distance"]
KNN_BLOCK = [0.5, 1, 2]
Q2A_SETTINGS = {"logreg": "lr_C1_cwNone", "gnb": "gnb_vs1e-09_raw", "knn": "knn_k5_uniform_b1"}
METRICS = ("macro_f1", "accuracy")

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---- representation steps (stateless, so nothing is learned outside the fit rows) ----
def log1p_cols(X, idx):
    X = np.array(X, dtype=float, copy=True)
    X[:, idx] = np.log1p(X[:, idx])
    return X


def scale_tail(X, start, factor):
    X = np.array(X, dtype=float, copy=True)
    X[:, start:] *= factor
    return X


def grid():
    """Candidates in the fixed grid order (used for exact-tie breaking)."""
    cands = []
    for c in LR_C:
        for cw in LR_CW:
            cands.append({"candidate_id": f"lr_C{c:g}_cw{cw or 'None'}", "family": "logreg",
                          "C": c, "class_weight": cw or "None"})
    for vs in GNB_VS:
        for rep in GNB_REP:
            cands.append({"candidate_id": f"gnb_vs{vs:.0e}_{rep}", "family": "gnb",
                          "var_smoothing": vs, "representation": rep})
    for k in KNN_K:
        for w in KNN_W:
            for b in KNN_BLOCK:
                cands.append({"candidate_id": f"knn_k{k}_{w}_b{b:g}", "family": "knn",
                              "n_neighbors": k, "weights": w, "block_weight": b})
    for i, c in enumerate(cands):
        c["grid_order"] = i
    return cands


def make_model(c):
    if c["family"] == "logreg":
        cw = None if c["class_weight"] == "None" else c["class_weight"]
        return Pipeline([("prep", make_preprocessor("scaled", FEATURES)),
                         ("clf", LogisticRegression(C=c["C"], class_weight=cw, **LR_BASE))])
    if c["family"] == "gnb":
        steps = [("prep", make_preprocessor("gnb", FEATURES))]
        if c["representation"] == "log1p":
            steps.append(("log1p", FunctionTransformer(log1p_cols, kw_args={"idx": COUNT_IDX})))
        steps.append(("clf", GaussianNB(var_smoothing=c["var_smoothing"])))
        return Pipeline(steps)
    return Pipeline([
        ("prep", make_preprocessor("scaled", FEATURES)),
        ("block", FunctionTransformer(scale_tail, kw_args={"start": N_NUM,
                                                           "factor": float(np.sqrt(c["block_weight"]))})),
        ("clf", KNeighborsClassifier(n_neighbors=c["n_neighbors"], weights=c["weights"],
                                     metric="euclidean")),
    ])


def knn_reference(Zfit, yfit, Zev, ks, chunk=32):
    """BLAS-free k-NN predictions for every (k, weights) on one representation.

    Squared distances from plain broadcasting; stable argsort; sklearn's rule for
    distance weights (rows with an exact-zero distance vote only with those
    neighbours). Also flags rows where the k-th and (k+1)-th distances tie.
    """
    classes = np.array(C.CLASS_ORDER)
    yidx = np.searchsorted(classes, yfit)
    kmax = max(ks) + 1
    nd, ni = [], []
    for s in range(0, len(Zev), chunk):
        d2 = ((Zev[s:s + chunk, None, :] - Zfit[None, :, :]) ** 2).sum(axis=2)
        order = np.argsort(d2, axis=1, kind="stable")[:, :kmax]
        ni.append(order)
        nd.append(np.sqrt(np.take_along_axis(d2, order, axis=1)))
    nd, ni = np.vstack(nd), np.vstack(ni)
    out = {}
    for k in ks:
        lab = yidx[ni[:, :k]]
        d = nd[:, :k]
        tie = np.isclose(nd[:, k - 1], nd[:, k], rtol=0, atol=1e-9)
        for w in KNN_W:
            if w == "uniform":
                wt = np.ones_like(d)
            else:
                with np.errstate(divide="ignore"):
                    wt = 1.0 / d
                zero = (d == 0)
                anyz = zero.any(axis=1)
                wt[anyz] = zero[anyz].astype(float)
            votes = np.zeros((len(d), len(classes)))
            for j in range(len(classes)):
                votes[:, j] = (wt * (lab == j)).sum(axis=1)
            srt = np.sort(votes, axis=1)
            near_vote_tie = np.isclose(srt[:, -1], srt[:, -2], rtol=1e-9, atol=1e-12)
            out[(k, w)] = (classes[votes.argmax(axis=1)], tie, near_vote_tie)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_student_with_splits()
    by_id = df.set_index("row_id")
    train_ids = set(df.loc[df.split == "train", "row_id"])
    cands = grid()
    check("grid size: 10 LR + 12 GNB + 42 k-NN = 64 candidates",
          [sum(c["family"] == f for c in cands) for f in ("logreg", "gnb", "knn")] == [10, 12, 42]
          and len(cands) == 64)
    check("inputs == FEATURES_MAIN (24), no 2nd-semester/ambiguous/id/label field",
          len(FEATURES) == 24 and not set(FEATURES) & (set(C.FEATURES_LEAKAGE_ONLY) | set(C.FEATURES_AMBIGUOUS)
                                                       | {C.TARGET, "row_id", "split", "cv_fold"}))
    check("log1p targets exactly the five 1st-semester count fields (grade excluded)",
          len(COUNT_COLS) == 5 and "Curricular units 1st sem (grade)" not in COUNT_COLS
          and set(COUNT_COLS) <= set(NUM_COLS), COUNT_COLS)

    folds = list(student_train_folds(df))
    fold_rows, oof_cols, fit_log = [], {}, []
    oof_index = None
    knn_ref_stats = {"n_pred": 0, "n_mismatch": 0, "n_mismatch_unexplained": 0}
    block_checks, log_checks = [], []

    for k, fit_ids, eval_ids in folds:
        Xfit, yfit = by_id.loc[fit_ids, FEATURES], by_id.loc[fit_ids, C.TARGET]
        Xev, yev = by_id.loc[eval_ids, FEATURES], by_id.loc[eval_ids, C.TARGET]
        fit_med = Xfit[NUM_COLS].median().to_numpy()
        knn_Z = {}          # block weight -> (Zfit, Zev) from fitted pipelines (for reference check)
        for c in cands:
            model = make_model(c)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model.fit(Xfit, yfit)
                pred = model.predict(Xev)
            prep, clf = model.named_steps["prep"], model.named_steps["clf"]
            num = prep.named_transformers_["num"]
            row = {"candidate_id": c["candidate_id"], "family": c["family"], "fold": k,
                   "n_fit": len(fit_ids), "n_eval": len(eval_ids), "classes": ";".join(clf.classes_),
                   "fit_medians_match": bool(np.allclose(num.named_steps["impute"].statistics_, fit_med)),
                   "num_cols_match": list(prep.transformers_[0][2]) == NUM_COLS
                   and prep.output_indices_["num"] == slice(0, N_NUM),
                   "n_raw_inputs": len(prep.feature_names_in_),
                   "convergence_warnings": sum(issubclass(x.category, ConvergenceWarning) for x in w),
                   "blas_runtime_warnings": sum(issubclass(x.category, RuntimeWarning) for x in w)}
            if "scale" in num.named_steps:
                row["scaler_rows_seen"] = int(num.named_steps["scale"].n_samples_seen_)
            Zev = model[:-1].transform(Xev)
            if c["family"] == "logreg":
                row["lr_n_iter"] = int(clf.n_iter_.max())
                if c["class_weight"] == "balanced":
                    cnt = yfit.value_counts().reindex(C.CLASS_ORDER).to_numpy()
                    expected_w = len(yfit) / (len(C.CLASS_ORDER) * cnt)
                    got = compute_class_weight("balanced", classes=clf.classes_, y=yfit)
                    row["balanced_weights_from_fit_fold"] = bool(np.allclose(got, expected_w))
                    row["class_weights"] = ";".join(f"{x:.6f}" for x in expected_w)
                dec = np.einsum("ij,kj->ik", Zev, clf.coef_) + clf.intercept_
                row["blas_free_match"] = bool(np.isfinite(clf.coef_).all()
                                              and np.array_equal(clf.classes_[dec.argmax(axis=1)], pred))
            elif c["family"] == "gnb":
                row["model_rows_seen"] = int(clf.class_count_.sum())
                row["n_model_inputs"] = int(clf.n_features_in_)
                if c["representation"] == "log1p":
                    Zp = prep.transform(Xev)
                    Zl = model[:-1].transform(Xev)
                    other = [i for i in range(N_NUM) if i not in COUNT_IDX]
                    raw_fit = prep.transform(Xfit)[:, COUNT_IDX]
                    log_checks.append(
                        np.allclose(Zl[:, COUNT_IDX], np.log1p(Zp[:, COUNT_IDX]))
                        and np.array_equal(Zl[:, other], Zp[:, other])
                        and (raw_fit >= 0).all() and (Zp[:, COUNT_IDX] >= 0).all()
                        and np.array_equal(Zl[:, COUNT_IDX] == 0, Zp[:, COUNT_IDX] == 0))
            else:
                row["model_rows_seen"] = int(clf.n_samples_fit_)
                b = c["block_weight"]
                if b not in knn_Z:
                    knn_Z[b] = (model[:-1].transform(Xfit), Zev)
            fit_log.append(row)

            fold_rows.append({"candidate_id": c["candidate_id"], "fold": k,
                              "macro_f1": f1_score(yev, pred, labels=C.CLASS_ORDER, average="macro",
                                                   zero_division=0),
                              "accuracy": accuracy_score(yev, pred)})
            oof_cols.setdefault(c["candidate_id"], []).append(pd.Series(pred, index=eval_ids))

        # block weighting: numeric block unchanged, nominal+binary scaled by sqrt(w), and the
        # squared distance splits into num + w * (nom+bin) parts
        Z1f, Z1e = knn_Z[1]
        for b, (Zf, Ze) in knn_Z.items():
            ok = (np.array_equal(Zf[:, :N_NUM], Z1f[:, :N_NUM])
                  and np.allclose(Zf[:, N_NUM:], np.sqrt(b) * Z1f[:, N_NUM:])
                  and np.allclose(Ze[:, N_NUM:], np.sqrt(b) * Z1e[:, N_NUM:]))
            dnum = ((Z1e[:20, None, :N_NUM] - Z1f[None, :50, :N_NUM]) ** 2).sum(2)
            dcat = ((Z1e[:20, None, N_NUM:] - Z1f[None, :50, N_NUM:]) ** 2).sum(2)
            dfull = ((Ze[:20, None, :] - Zf[None, :50, :]) ** 2).sum(2)
            ok &= np.allclose(dfull, dnum + b * dcat)
            block_checks.append(ok)

        # independent BLAS-free k-NN for every (k, weights, block weight) of this fold
        for b, (Zf, Ze) in knn_Z.items():
            ref = knn_reference(Zf, yfit.to_numpy(), Ze, KNN_K)
            for (kk, w), (rp, tie, vtie) in ref.items():
                got = oof_cols[f"knn_k{kk}_{w}_b{b:g}"][-1].to_numpy()
                mism = rp != got
                knn_ref_stats["n_pred"] += len(rp)
                knn_ref_stats["n_mismatch"] += int(mism.sum())
                knn_ref_stats["n_mismatch_unexplained"] += int((mism & ~tie & ~vtie).sum())

    # ---- assemble ------------------------------------------------------------------
    scores = pd.DataFrame(fold_rows)
    fl = pd.DataFrame(fit_log)
    meta = pd.DataFrame(cands)
    oof = pd.DataFrame({cid: pd.concat(parts) for cid, parts in oof_cols.items()})
    oof.index.name = "row_id"
    fold_of = pd.Series({rid: k for k, _, ev in folds for rid in ev})
    oof.insert(0, "fold", fold_of.reindex(oof.index).to_numpy())
    oof.insert(1, "y_true", by_id.loc[oof.index, C.TARGET].to_numpy())
    oof = oof.sort_index().reset_index()

    # ---- integrity checks ------------------------------------------------------------
    for k, fit_ids, eval_ids in folds:
        check(f"fold {k}: fit/eval disjoint, train split only, sizes",
              not set(fit_ids) & set(eval_ids) and set(fit_ids) | set(eval_ids) <= train_ids,
              f"fit={len(fit_ids)} eval={len(eval_ids)}")
    # every candidate used the same fold objects (single loop), so its OOF rows per fold are identical
    same_rows = all(set(oof.loc[oof.fold == k, "row_id"]) == set(ev) for k, _, ev in folds)
    check("all 64 candidates predict the same out-of-fold row_ids per fold (one shared fold loop)",
          same_rows and fl.groupby("fold").n_eval.nunique().eq(1).all()
          and fl.groupby("fold").n_fit.nunique().eq(1).all())
    check("every candidate predicted each of the 2,654 train rows exactly once",
          len(oof) == 2654 and oof.row_id.is_unique and set(oof.row_id) == train_ids
          and not oof.isna().any().any() and oof.shape[1] == 3 + 64)
    check("320 candidate x fold fits", len(fl) == 320 and len(scores) == 320)
    check("class order == CLASS_ORDER for every fit", (fl.classes == ";".join(C.CLASS_ORDER)).all())
    check("numeric block columns/order as expected in every fit", fl.num_cols_match.all())
    check("imputation medians == fit-row medians in every fit", fl.fit_medians_match.all())
    sc = fl[fl.scaler_rows_seen.notna()]
    check("LR/k-NN scaler fitted on exactly the fit rows (260 fits)",
          len(sc) == 260 and (sc.scaler_rows_seen == sc.n_fit).all())
    ms = fl[fl.model_rows_seen.notna()]
    check("GNB/k-NN estimator saw exactly the fit rows (270 fits)",
          len(ms) == 270 and (ms.model_rows_seen == ms.n_fit).all())
    check("LR/k-NN use the 24 raw inputs; GNB the 10 numeric/ordinal inputs",
          (fl.loc[fl.family != "gnb", "n_raw_inputs"] == 24).all()
          and (fl.loc[fl.family == "gnb", "n_model_inputs"] == 10).all())
    bw = fl.loc[fl.balanced_weights_from_fit_fold.notna(), "balanced_weights_from_fit_fold"]
    check("LR balanced class weights == n_fit / (3 * fit-fold class counts) (25 fits)",
          len(bw) == 25 and bw.all(), ", ".join(sorted(fl.class_weights.dropna().unique())))
    check("GNB log1p: only the five counts transformed, after imputation; counts >= 0; zeros stay 0",
          len(log_checks) == 30 and all(log_checks))
    check("k-NN block weight: numeric block unchanged, nominal+binary x sqrt(w), "
          "squared distance = num + w * (nominal+binary)", len(block_checks) == 15 and all(block_checks))
    check("k-NN predictions match a BLAS-free reference (mismatches only on distance/vote ties)",
          knn_ref_stats["n_mismatch_unexplained"] == 0, json.dumps(knn_ref_stats))
    lr = fl[fl.family == "logreg"]
    check("LR predictions match BLAS-free einsum decision values", lr.blas_free_match.all())
    check("LR: no convergence warning", lr.convergence_warnings.sum() == 0,
          f"max n_iter={lr.lr_n_iter.max()} / {LR_BASE['max_iter']}")

    ok = True
    for k, part in oof.groupby("fold"):
        for cid in meta.candidate_id:
            r = scores[(scores.candidate_id == cid) & (scores.fold == k)].iloc[0]
            ok &= np.isclose(f1_score(part.y_true, part[cid], labels=C.CLASS_ORDER, average="macro",
                                      zero_division=0), r.macro_f1, atol=1e-12)
            ok &= np.isclose(accuracy_score(part.y_true, part[cid]), r.accuracy, atol=1e-12)
    check("fold metrics reproduce from the saved OOF predictions", ok)

    # ---- Q2(a) reference ------------------------------------------------------------------
    q2a_scores = pd.read_csv(Q2A / "q2a_fold_scores.csv")
    q2a_oof = pd.read_csv(Q2A / "q2a_oof_predictions.csv").set_index("row_id")
    ref_rows = []
    for fam, cid in Q2A_SETTINGS.items():
        for k in range(C.N_FOLDS):
            a = q2a_scores[(q2a_scores.model == fam) & (q2a_scores.fold == k)].iloc[0]
            b = scores[(scores.candidate_id == cid) & (scores.fold == k)].iloc[0]
            pa = q2a_oof.loc[oof.loc[oof.fold == k, "row_id"], f"pred_{fam}"].to_numpy()
            pb = oof.loc[oof.fold == k, cid].to_numpy()
            ref_rows.append({"family": fam, "candidate_id": cid, "fold": k,
                             "macro_f1_q2a": a.macro_f1, "macro_f1_q2b": b.macro_f1,
                             "accuracy_q2a": a.accuracy, "accuracy_q2b": b.accuracy,
                             "abs_diff_macro_f1": abs(a.macro_f1 - b.macro_f1),
                             "abs_diff_accuracy": abs(a.accuracy - b.accuracy),
                             "n_prediction_differences": int((pa != pb).sum())})
    ref = pd.DataFrame(ref_rows)
    check("Q2(a) settings reproduce saved Q2(a) fold scores and OOF predictions exactly",
          (ref.abs_diff_macro_f1 == 0).all() and (ref.abs_diff_accuracy == 0).all()
          and (ref.n_prediction_differences == 0).all(),
          f"max |dF1|={ref.abs_diff_macro_f1.max():.2e}, prediction differences="
          f"{ref.n_prediction_differences.sum()}")

    # ---- summary and selection -----------------------------------------------------------
    piv = {m: scores.pivot(index="candidate_id", columns="fold", values=m) for m in METRICS}
    summ = meta.copy()
    for m in METRICS:
        p = piv[m].reindex(summ.candidate_id)
        for k in range(C.N_FOLDS):
            summ[f"{m}_fold{k}"] = p[k].to_numpy()
        summ[f"{m}_mean"] = p.mean(axis=1).to_numpy()
        summ[f"{m}_sd_sample"] = p.std(axis=1, ddof=1).to_numpy()
    summ["rank_in_family"] = (summ.sort_values(["macro_f1_mean", "grid_order"], ascending=[False, True])
                              .groupby("family").cumcount() + 1).reindex(summ.index)
    summ["selected"] = summ.rank_in_family == 1
    sel = summ[summ.selected].sort_values("grid_order")
    tie_info = {}
    for fam, g in summ.groupby("family"):
        best = g.macro_f1_mean.max()
        tie_info[fam] = {"n_exact_ties_at_best": int((g.macro_f1_mean == best).sum()),
                         "gap_to_second": float(best - g.macro_f1_mean.nlargest(2).iloc[-1])}
    check("exactly one selected candidate per family", sel.family.tolist() == ["logreg", "gnb", "knn"])

    dummy = pd.read_csv(Q2A / "q2a_summary.csv").query("model == 'majority_dummy'")
    dummy_ref = {r.metric: {"mean": r["mean"], "sd_sample": r.sd_sample} for _, r in dummy.iterrows()}

    lrw = scores[scores.candidate_id.isin(["lr_C1_cwNone", "lr_C1_cwbalanced"])].pivot(
        index="fold", columns="candidate_id", values=list(METRICS))
    paired = pd.DataFrame({"fold": range(C.N_FOLDS)})
    for m in METRICS:
        paired[f"{m}_cwNone"] = lrw[(m, "lr_C1_cwNone")].to_numpy()
        paired[f"{m}_cwbalanced"] = lrw[(m, "lr_C1_cwbalanced")].to_numpy()
        paired[f"{m}_diff_balanced_minus_None"] = paired[f"{m}_cwbalanced"] - paired[f"{m}_cwNone"]

    # ---- write -----------------------------------------------------------------------------
    param_cols = ["C", "class_weight", "var_smoothing", "representation", "n_neighbors", "weights",
                  "block_weight"]
    scores.merge(meta[["candidate_id", "family", "grid_order"] + param_cols], on="candidate_id") \
        .sort_values(["grid_order", "fold"]).to_csv(OUT / "q2b_grid_fold_scores.csv", index=False)
    summ.to_csv(OUT / "q2b_grid_summary.csv", index=False)
    sel.to_csv(OUT / "q2b_selected.csv", index=False)
    oof.to_csv(OUT / "q2b_oof_predictions.csv", index=False)
    paired.to_csv(OUT / "q2b_lr_C1_class_weight_paired.csv", index=False)
    ref.to_csv(OUT / "q2b_q2a_reference_check.csv", index=False)
    fl.to_csv(OUT / "q2b_fit_log.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "q2b_checks.csv", index=False)

    def clean(d):
        return {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in d.items()
                if k in ["candidate_id", "family", "grid_order", *param_cols, "macro_f1_mean",
                         "macro_f1_sd_sample", "accuracy_mean", "accuracy_sd_sample"]
                and not (isinstance(v, float) and np.isnan(v))}

    selected = {r.family: clean(r.to_dict()) for _, r in sel.iterrows()}
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q2(b) hyperparameter and representation grid (5 saved train folds)",
        "selection_rule": "per family, highest unrounded mean CV Macro-F1; exact tie -> first in grid order",
        "grid": {"logreg": {"C": LR_C, "class_weight": ["None", "balanced"], **LR_BASE},
                 "gnb": {"var_smoothing": GNB_VS, "representation": GNB_REP, "log1p_columns": COUNT_COLS},
                 "knn": {"n_neighbors": KNN_K, "weights": KNN_W, "block_weight_nominal_binary": KNN_BLOCK,
                         "metric": "euclidean"}},
        "n_candidates": len(cands), "n_fits": len(fl),
        "rows_used": "train split only (2,654 rows), 5 saved folds; validation and final test not used",
        "selected": selected, "ties": tie_info,
        "majority_dummy_reference_q2a": dummy_ref,
        "knn_reference_check": knn_ref_stats,
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"student_splits.csv": sha256_file(C.SPLIT_DIR / "student_splits.csv"),
                          "q2a_fold_scores.csv": sha256_file(Q2A / "q2a_fold_scores.csv"),
                          "q2a_oof_predictions.csv": sha256_file(Q2A / "q2a_oof_predictions.csv")},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(OUT / "q2b_selected.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    show = ["candidate_id", "macro_f1_mean", "macro_f1_sd_sample", "accuracy_mean", "accuracy_sd_sample",
            "rank_in_family"]
    print("\n", summ[show].round(4).to_string(index=False))
    print("\nselected:\n", sel[show].round(4).to_string(index=False))
    print("\nties:", tie_info)
    print("\n", paired.round(4).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
