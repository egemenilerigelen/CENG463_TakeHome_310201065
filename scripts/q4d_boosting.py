"""Q4(d) boosting: n_estimators x learning_rate for AdaBoost and Gradient Boosting on the 5 saved train folds.

Grid per family (16 candidates x 5 folds = 80 CV fits; 160 in total):
    n_estimators   25, 50, 100, 200
    learning_rate  0.025, 0.1, 0.5, 1.0
Every other setting at the Q4(a) default: AdaBoostClassifier(random_state=463) -> depth-1
decision stumps, SAMME (sklearn 1.6 'deprecated' default = discrete SAMME);
GradientBoostingClassifier(random_state=463) -> log_loss, depth-3 regression trees,
subsample=1.0, no early stopping. No class-weight sample_weight. Every fit builds a new
Pipeline (make_preprocessor("tree") -> estimator), so imputation and one-hot categories are
learned on that fit's rows only.

Rows. Only the 2,654 train rows are parsed from the raw archive (24 inputs + Target). From
the membership file row_id/split/cv_fold are read for all rows and Target only on train
lines. Validation and final-test inputs and labels are never parsed.

Recorded per fit: fit-row and out-of-fold Macro-F1 / Accuracy, requested and realised
boosting stages, AdaBoost early stop (and its reason), trees per stage and total trees,
tree depth / leaves. Selection per family: highest mean CV Macro-F1; within 1e-12 of the
best: fewer n_estimators, then smaller learning_rate. The selection is written to
q4d_selection_frozen.json. Starting settings AdaBoost 50/1.0 and GB 100/0.1 must reproduce
the Q4(a) OOF classes, probabilities and fold scores exactly.

Figure: one panel per family, n_estimators on the x axis, one colour per learning rate,
fit (dashed) and mean CV (solid) Macro-F1 with +-1 sample SD over the 5 folds; the source
table is saved next to it.

Separate validation, timing and feature importance (Q4(e)) and the final test (Q5) are out of scope.

Usage: python scripts/q4d_boosting.py [--out-dir DIR]   (default: outputs/q4d)
Exit status 1 if any check fails.
"""
import argparse
import io
import itertools
import json
import platform
import sys
import warnings
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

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

FAMILIES = ["adaboost", "gradient_boosting"]
PREFIX = {"adaboost": "ada", "gradient_boosting": "gb"}
N_EST = [25, 50, 100, 200]
LRS = [0.025, 0.1, 0.5, 1.0]
TIE_TOL = 1e-12
BASELINE = {"adaboost": {"n_estimators": 50, "learning_rate": 1.0},
            "gradient_boosting": {"n_estimators": 100, "learning_rate": 0.1}}
EXCLUDED = C.TIER_SEM2 + C.TIER_AMBIGUOUS + ["row_id", "split", "cv_fold"]
# ordinal blue ramp (dataviz reference palette, steps 250/400/550/700): light = slow, dark = fast
LR_COLOR = {0.025: "#84b9f3", 0.1: "#338ced", 0.5: "#1b64be", 1.0: "#0e3d7e"}
STAGED_AT = [25, 50, 100]
ANNOT_OFFSET = {"adaboost": (-80, 55), "gradient_boosting": (-85, -60)}   # selected-point label placement

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def cand_id(fam, n_estimators, learning_rate):
    n, lr = n_estimators, learning_rate
    return f"{PREFIX[fam]}_n{n}_lr{lr:g}"


def grid():
    cands = []
    for fam in FAMILIES:
        for n, lr in itertools.product(N_EST, LRS):
            cands.append({"family": fam, "candidate_id": cand_id(fam, n, lr), "grid_order": len(cands),
                          "n_estimators": n, "learning_rate": lr})
    return cands


def make_model(c):
    if c["family"] == "adaboost":
        est = AdaBoostClassifier(n_estimators=c["n_estimators"], learning_rate=c["learning_rate"], random_state=C.SEED)
    else:
        est = GradientBoostingClassifier(n_estimators=c["n_estimators"], learning_rate=c["learning_rate"],
                                         random_state=C.SEED)
    return Pipeline([("prep", make_preprocessor("tree", FEATURES)), ("clf", est)])


# ---- data: train rows and allowed columns only ------------------------------------------------------
def load_train_frame():
    mem = pd.read_csv(SPLITS, usecols=["row_id", "split", "cv_fold"])
    src = C.SOURCES["student"]
    path = C.RAW_DIR / src["zip_name"]
    digest = D.sha256_file(path)
    if digest != src["zip_sha256"]:
        raise ValueError(f"{path.name}: sha256 {digest} != pinned")
    with zipfile.ZipFile(path) as zf:
        raw = zf.read(src["member"])
    ids = np.sort(mem.loc[mem.split == "train", "row_id"].to_numpy())
    keep = set(ids.tolist())
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig",
                     usecols=lambda col: col.strip() in ALLOWED,
                     skiprows=lambda i: i > 0 and (i - 1) not in keep)
    df.columns = [c.strip() for c in df.columns]
    if len(df) != len(ids):
        raise ValueError(f"parsed {len(df)} rows, expected {len(ids)}")
    df.insert(0, "row_id", ids)
    df = df.merge(mem[["row_id", "cv_fold"]], on="row_id", how="left", validate="one_to_one")
    pos = set(np.flatnonzero(mem.split.to_numpy() == "train"))
    mlab = pd.read_csv(SPLITS, usecols=["row_id", "Target"], skiprows=lambda i: i > 0 and (i - 1) not in pos)
    info = {"raw_sha256": digest, "raw_lines": raw.count(b"\n"), "membership": mem, "train_ids": ids,
            "membership_train_labels": mlab.set_index("row_id")["Target"]}
    return df.set_index("row_id", drop=False), info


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


def ensemble_stats(clf, family, yfit):
    """Requested / realised stages, trees per stage, total trees, tree shape; AdaBoost early stop."""
    n_req = clf.n_estimators
    if family == "adaboost":
        trees = list(clf.estimators_)
        stages = len(trees)
        per_stage = 1
        early = stages < n_req
        reason = ""
        if early:
            reason = "zero_weighted_error" if clf.estimator_errors_[stages - 1] <= 0 else "error_at_or_above_chance"
        extra = {"base_max_depth": clf.estimator_.max_depth, "algorithm_param": str(clf.algorithm),
                 "n_nonzero_stage_weights": int((clf.estimator_weights_[:stages] > 0).sum()),
                 "last_stage_weighted_error": float(clf.estimator_errors_[stages - 1]),
                 "init_prior_matches_fit_labels": None}
    else:
        stages = int(clf.n_estimators_)
        per_stage = int(clf.estimators_.shape[1])
        trees = list(clf.estimators_.ravel())
        early, reason = stages < n_req, ""
        freq = yfit.value_counts(normalize=True).reindex(clf.classes_).to_numpy()
        extra = {"base_max_depth": clf.max_depth, "algorithm_param": f"loss={clf.loss}",
                 "n_nonzero_stage_weights": None, "last_stage_weighted_error": None,
                 "init_prior_matches_fit_labels": bool(np.allclose(clf.init_.class_prior_, freq))}
    return {"stages_requested": n_req, "stages_realized": stages, "early_stopped": bool(early),
            "early_stop_reason": reason, "trees_per_stage": per_stage, "total_trees": len(trees),
            "tree_depth_max": int(max(t.get_depth() for t in trees)),
            "tree_leaves_mean": float(np.mean([t.get_n_leaves() for t in trees])), **extra}


def staged_eval_preds(clf, Xe_t):
    """Eval-row predictions after each stage (class labels)."""
    return [np.asarray(p) for p in clf.staged_predict(Xe_t)]


def draw(src, path_png, path_pdf, sel):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    titles = {"adaboost": "AdaBoost (depth-1 stumps, SAMME)\n1 tree per stage",
              "gradient_boosting": "Gradient Boosting (log_loss, depth-3 trees)\n3 trees per stage (one per class)"}
    for ax, fam in zip(axes, FAMILIES):
        s = src[src.family == fam]
        for lr in LRS:
            t = s[s.learning_rate == lr].sort_values("n_estimators")
            col = LR_COLOR[lr]
            ax.errorbar(t.n_estimators, t.fit_macro_f1_mean, yerr=t.fit_macro_f1_sd, color=col, lw=2, ls="--",
                        marker="o", ms=5, mfc="white", mew=1.5, capsize=3, elinewidth=1)
            ax.errorbar(t.n_estimators, t.cv_macro_f1_mean, yerr=t.cv_macro_f1_sd, color=col, lw=2, ls="-",
                        marker="o", ms=6, capsize=3, elinewidth=1)
        r = sel[fam]
        ax.plot([r["n_estimators"]], [r["cv_macro_f1_mean"]], marker="o", ms=14, mfc="none", mec="#222222", mew=1.2)
        ax.annotate(f"selected {r['n_estimators']} / {r['learning_rate']:g}\nCV {r['cv_macro_f1_mean']:.3f} "
                    f"(SD {r['cv_macro_f1_sd']:.3f})",
                    (r["n_estimators"], r["cv_macro_f1_mean"]), xytext=ANNOT_OFFSET[fam], textcoords="offset points",
                    ha="center", fontsize=8, color="#222222",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.6),
                    arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7))
        ax.set_xscale("log", base=2)
        ax.set_xticks(N_EST)
        ax.set_xticklabels([str(n) for n in N_EST])
        ax.minorticks_off()
        ax.set_xlabel("n_estimators (boosting stages requested; log scale)")
        ax.set_title(titles[fam], fontsize=10)
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Macro-F1")
    handles = [Line2D([], [], color=LR_COLOR[lr], lw=2, marker="o", label=f"learning_rate {lr:g}") for lr in LRS]
    handles += [Line2D([], [], color="#555555", lw=2, ls="-", marker="o", label="mean CV (out-of-fold)"),
                Line2D([], [], color="#555555", lw=2, ls="--", marker="o", mfc="white", label="mean fit rows")]
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Q4(d) Macro-F1 vs boosting stages on the 5 saved train folds "
                 "(error bars: ±1 sample SD over 5 folds, ddof=1)", fontsize=10.5)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    fig.savefig(path_png, dpi=200)
    fig.savefig(path_pdf, metadata={"CreationDate": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q4d", help="output directory (default: outputs/q4d)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    tr, info = load_train_frame()
    mem, train_ids = info["membership"], info["train_ids"]
    non_train = set(mem.loc[mem.split != "train", "row_id"])
    check("raw archive hash pinned; one line per record (4,424 + header)", info["raw_lines"] == 4425,
          f"lines={info['raw_lines']}")
    check("analysis frame = the 2,654 train rows only; columns = 24 inputs + Target (+ row_id, cv_fold)",
          len(tr) == 2654 and not set(tr.row_id) & non_train
          and set(tr.columns) == ALLOWED | {"row_id", "cv_fold"} and tr.cv_fold.between(0, 4).all())
    lab = info["membership_train_labels"]
    check("raw train labels == membership-file train labels (only train lines parsed)",
          len(lab) == 2654 and (lab.reindex(tr.row_id).to_numpy() == tr[C.TARGET].to_numpy()).all())
    check("no excluded field (2nd semester, ambiguous-time, row_id, split, cv_fold, Target) is a model input",
          not (set(EXCLUDED) | {C.TARGET}) & set(FEATURES) and len(FEATURES) == 24
          and FEATURES == C.TIER_ENROLLMENT + C.TIER_SEM1)

    X, y = tr[FEATURES], tr[C.TARGET]
    cands = grid()
    folds = list(D.student_train_folds(tr.assign(split="train")))
    check("5 folds: sizes 531/531/531/531/530, every train row held out once, fit/eval disjoint",
          [len(e) for _, _, e in folds] == [531, 531, 531, 531, 530]
          and np.array_equal(np.sort(np.concatenate([e for _, _, e in folds])), train_ids)
          and all(not set(f) & set(e) for _, f, e in folds))

    fold_rows, oof, staged_rows = [], {}, []
    for k, fit_ids, ev_ids in folds:
        Xf, yf, Xe, ye = X.loc[fit_ids], y.loc[fit_ids], X.loc[ev_ids], y.loc[ev_ids].to_numpy()
        ref = fold_reference_stats(Xf)
        sep_pred = {}
        for c in cands:
            model = make_model(c)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                model.fit(Xf, yf)
                pf = model.predict(Xf)
                pe = model.predict(Xe)
                pr = model.predict_proba(Xe)
            prep, clf = model.named_steps["prep"], model.named_steps["clf"]
            order = [list(clf.classes_).index(cl) for cl in CLASSES]
            P = pr[:, order]
            sf, se = scores(yf.to_numpy(), pf), scores(ye, pe)
            fold_rows.append({
                "family": c["family"], "candidate_id": c["candidate_id"], "grid_order": c["grid_order"], "fold": k,
                "n_estimators": c["n_estimators"], "learning_rate": c["learning_rate"],
                "n_fit": len(fit_ids), "n_eval": len(ev_ids),
                "fit_macro_f1": sf["macro_f1"], "fit_accuracy": sf["accuracy"],
                "cv_macro_f1": se["macro_f1"], "cv_accuracy": se["accuracy"],
                **ensemble_stats(clf, c["family"], yf),
                "fit_eval_overlap": len(set(fit_ids) & set(ev_ids)),
                "rows_outside_train": len((set(fit_ids) | set(ev_ids)) - set(train_ids)),
                "n_raw_inputs": len(prep.feature_names_in_),
                "raw_inputs_fixed_order": list(prep.feature_names_in_) == FEATURES,
                "prep_learned_from_fit_rows": prep_learned_from(prep, ref),
                "n_model_columns": int(clf.n_features_in_),
                "classes_cover_order": set(clf.classes_) == set(CLASSES),
                "proba_rows_sum_to_1": bool(np.allclose(P.sum(axis=1), 1)),
                "pred_equals_argmax_proba": bool(np.array_equal(np.array(CLASSES)[P.argmax(1)], pe)),
                "n_warnings": len(w), "warnings": "; ".join(sorted({f"{x.category.__name__}: {str(x.message)[:80]}"
                                                                     for x in w}))})
            oof.setdefault(c["candidate_id"], {})[k] = (ev_ids, pe, P)
            sep_pred[(c["family"], c["n_estimators"], c["learning_rate"])] = pe
            if c["n_estimators"] == max(N_EST):
                st = staged_eval_preds(clf, prep.transform(Xe))
                for m in STAGED_AT:
                    if m <= len(st):
                        staged_rows.append({"family": c["family"], "learning_rate": c["learning_rate"], "fold": k,
                                            "stage": m, "staged_from": max(N_EST),
                                            "equals_separate_fit": bool(np.array_equal(
                                                st[m - 1], sep_pred.get((c["family"], m, c["learning_rate"]))))})
        print(f"fold {k}: {len(cands)} candidates done")
    fold_df = pd.DataFrame(fold_rows)
    staged_df = pd.DataFrame(staged_rows)

    # ---- summary per candidate ----------------------------------------------------------------------
    g = fold_df.groupby("candidate_id", sort=False)
    summ = pd.DataFrame([{**{kk: c[kk] for kk in ("family", "candidate_id", "grid_order", "n_estimators",
                                                  "learning_rate")},
                          "cv_macro_f1_mean": gg.cv_macro_f1.mean(), "cv_macro_f1_sd": gg.cv_macro_f1.std(ddof=1),
                          "cv_accuracy_mean": gg.cv_accuracy.mean(), "cv_accuracy_sd": gg.cv_accuracy.std(ddof=1),
                          "fit_macro_f1_mean": gg.fit_macro_f1.mean(), "fit_macro_f1_sd": gg.fit_macro_f1.std(ddof=1),
                          "fit_accuracy_mean": gg.fit_accuracy.mean(),
                          "fit_minus_cv_macro_f1": gg.fit_macro_f1.mean() - gg.cv_macro_f1.mean(),
                          "stages_realized_mean": gg.stages_realized.mean(),
                          "stages_realized_min": gg.stages_realized.min(),
                          "folds_early_stopped": int(gg.early_stopped.sum()),
                          "total_trees_mean": gg.total_trees.mean(), "trees_per_stage": int(gg.trees_per_stage.iloc[0]),
                          "tree_leaves_mean": gg.tree_leaves_mean.mean(), "n_folds": len(gg)}
                         for c in cands for gg in [g.get_group(c["candidate_id"])]])
    summ["cv_macro_f1_rank_in_family"] = (summ.groupby("family").cv_macro_f1_mean
                                          .rank(ascending=False, method="min").astype(int))

    sel, tied_by, gap_by = {}, {}, {}
    for fam in FAMILIES:
        s = summ[summ.family == fam]
        best = s.cv_macro_f1_mean.max()
        t = s[s.cv_macro_f1_mean >= best - TIE_TOL].sort_values(["n_estimators", "learning_rate"])
        sel[fam] = t.iloc[0]
        tied_by[fam] = t.candidate_id.tolist()
        gap_by[fam] = float(best - s[s.cv_macro_f1_mean < best - TIE_TOL].cv_macro_f1_mean.max())

    # ---- one-axis comparisons: other setting and fold fixed; reference = Q4(a) default level ---------
    ax_rows = []
    for fam in FAMILIES:
        f = fold_df[fold_df.family == fam]
        for ax, other in (("n_estimators", "learning_rate"), ("learning_rate", "n_estimators")):
            refv = BASELINE[fam][ax]
            for (ov, k), grp in f.groupby([other, "fold"], sort=False):
                rr = grp[grp[ax] == refv].iloc[0]
                for _, r in grp.iterrows():
                    ax_rows.append({"family": fam, "axis": ax, f"fixed_{other}": ov, "fold": k, "level": r[ax],
                                    "reference_level": refv, "cv_macro_f1": r.cv_macro_f1,
                                    "fit_macro_f1": r.fit_macro_f1,
                                    "diff_cv_macro_f1_vs_ref": r.cv_macro_f1 - rr.cv_macro_f1,
                                    "diff_fit_macro_f1_vs_ref": r.fit_macro_f1 - rr.fit_macro_f1})
    ax_df = pd.DataFrame(ax_rows)
    ax_sum = (ax_df.groupby(["family", "axis", "level"], sort=False)
              .agg(reference_level=("reference_level", "first"), n_pairs=("diff_cv_macro_f1_vs_ref", "size"),
                   cv_macro_f1_mean=("cv_macro_f1", "mean"), fit_macro_f1_mean=("fit_macro_f1", "mean"),
                   diff_cv_macro_f1_mean=("diff_cv_macro_f1_vs_ref", "mean"),
                   pairs_higher=("diff_cv_macro_f1_vs_ref", lambda s: int((s > 0).sum())),
                   pairs_equal=("diff_cv_macro_f1_vs_ref", lambda s: int((s == 0).sum())),
                   pairs_lower=("diff_cv_macro_f1_vs_ref", lambda s: int((s < 0).sum())),
                   diff_fit_macro_f1_mean=("diff_fit_macro_f1_vs_ref", "mean"))
              .reset_index())

    # ---- figure source table --------------------------------------------------------------------------
    src = summ[["family", "candidate_id", "n_estimators", "learning_rate", "fit_macro_f1_mean", "fit_macro_f1_sd",
                "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd", "fit_minus_cv_macro_f1",
                "stages_realized_mean", "total_trees_mean", "trees_per_stage"]].copy()
    src["is_selected"] = src.candidate_id.isin([sel[f].candidate_id for f in FAMILIES])
    src["is_q4a_default"] = src.candidate_id.isin([cand_id(f, **BASELINE[f]) for f in FAMILIES])

    def oof_table(cid):
        rows = []
        for k in range(C.N_FOLDS):
            ids, pe, P = oof[cid][k]
            rows.append(pd.DataFrame({"candidate_id": cid, "row_id": ids, "cv_fold": k,
                                      "y_true": y.loc[ids].to_numpy(), "y_pred": pe,
                                      **{f"p_{cl}": P[:, j] for j, cl in enumerate(CLASSES)}}))
        return pd.concat(rows).sort_values("row_id").reset_index(drop=True)
    roles = []
    for fam in FAMILIES:
        b = cand_id(fam, **BASELINE[fam])
        roles.append((fam, "q4a_default", b))
        roles.append((fam, "selected", sel[fam].candidate_id))
    oof_parts, seen = [], set()
    for fam, role, cid in roles:
        if cid in seen:
            continue
        seen.add(cid)
        rl = [r for f_, r, c_ in roles if c_ == cid]
        oof_parts.append(oof_table(cid).assign(family=fam, role="+".join(rl)))
    oof_out = pd.concat(oof_parts)[["family", "role", "candidate_id", "row_id", "cv_fold", "y_true", "y_pred"]
                                   + [f"p_{cl}" for cl in CLASSES]]

    # ---- checks -----------------------------------------------------------------------------------------
    check("2 families x 16 candidates x 5 folds = 160 fits; every candidate uses the same 5 evaluation sets",
          len(fold_df) == 160 and (summ.n_folds == 5).all() and summ.groupby("family").size().eq(16).all()
          and all(np.array_equal(oof[c["candidate_id"]][k][0], folds[k][2]) for c in cands for k in range(5)))
    check("every fit: fit/eval disjoint, 0 rows outside train; 24 raw inputs in fixed order",
          (fold_df.fit_eval_overlap == 0).all() and (fold_df.rows_outside_train == 0).all()
          and (fold_df.n_raw_inputs == 24).all() and fold_df.raw_inputs_fixed_order.all())
    check("imputation statistics and one-hot categories learned from each fit's rows (160/160)",
          fold_df.prep_learned_from_fit_rows.all())
    ada, gb = fold_df[fold_df.family == "adaboost"], fold_df[fold_df.family == "gradient_boosting"]
    check("AdaBoost: depth-1 stumps (max tree depth 1), Q4(a) default algorithm param ('deprecated' = SAMME), "
          "1 tree per stage; total trees == realised stages",
          (ada.base_max_depth == 1).all() and (ada.tree_depth_max <= 1).all()
          and (ada.algorithm_param == "deprecated").all() and (ada.trees_per_stage == 1).all()
          and (ada.total_trees == ada.stages_realized).all())
    check("Gradient Boosting: log_loss, depth <= 3, 3 trees per stage, all stages realised, init prior from fit labels",
          (gb.algorithm_param == "loss=log_loss").all() and (gb.tree_depth_max <= 3).all()
          and (gb.trees_per_stage == 3).all() and (gb.stages_realized == gb.stages_requested).all()
          and (gb.total_trees == 3 * gb.stages_realized).all() and gb.init_prior_matches_fit_labels.all())
    check("AdaBoost early stops recorded (stages_realized < requested)", True,
          f"{int(ada.early_stopped.sum())} of {len(ada)} AdaBoost fits stopped early "
          f"{dict(ada[ada.early_stopped].groupby(['candidate_id', 'early_stop_reason']).size())}")
    check("classes cover CLASS_ORDER; probabilities sum to 1; prediction == argmax probability; no warnings",
          fold_df.classes_cover_order.all() and fold_df.proba_rows_sum_to_1.all()
          and fold_df.pred_equals_argmax_proba.all() and (fold_df.n_warnings == 0).all(),
          "" if (fold_df.n_warnings == 0).all() else fold_df.warnings.unique()[:3])
    q4a_oof = pd.read_csv(Q4A / "q4a_oof_predictions.csv", float_precision="round_trip")
    q4a_f = pd.read_csv(Q4A / "q4a_fold_scores.csv")
    pc = [f"p_{cl}" for cl in CLASSES]
    for fam in FAMILIES:
        b = cand_id(fam, **BASELINE[fam])
        qo = q4a_oof[q4a_oof.model == fam].sort_values("row_id")
        bo = oof_table(b)
        check(f"{fam} {BASELINE[fam]['n_estimators']}/{BASELINE[fam]['learning_rate']:g} reproduces Q4(a) OOF "
              "classes and probabilities exactly",
              np.array_equal(bo.row_id, qo.row_id) and np.array_equal(bo.cv_fold, qo.cv_fold)
              and (bo.y_pred.to_numpy() == qo.y_pred.to_numpy()).all()
              and np.array_equal(bo[pc].to_numpy(), qo[pc].to_numpy()))
        qf = q4a_f[q4a_f.model == fam].sort_values("fold")
        bf = fold_df[fold_df.candidate_id == b].sort_values("fold")
        check(f"{fam} default fold Macro-F1 / Accuracy == Q4(a) fold scores (exact)",
              np.array_equal(bf.cv_macro_f1.to_numpy(), qf.macro_f1.to_numpy())
              and np.array_equal(bf.cv_accuracy.to_numpy(), qf.accuracy.to_numpy()))
    check("selection per family: best mean CV Macro-F1, ties -> fewer n_estimators then smaller learning_rate",
          all(sel[f].cv_macro_f1_mean == summ[summ.family == f].cv_macro_f1_mean.max() for f in FAMILIES),
          {f: f"{sel[f].candidate_id} ties={len(tied_by[f])} gap={gap_by[f]:.6f}" for f in FAMILIES})
    check("staged predictions of the 200-stage fits at stages 25/50/100 == separate fits (n_estimators is a stage axis)",
          len(staged_df) > 0 and staged_df.equals_separate_fit.all(),
          f"{int(staged_df.equals_separate_fit.sum())}/{len(staged_df)} equal")
    check("one-axis comparisons: 4 fixed levels x 5 folds = 20 pairs per level; reference diffs are 0",
          (ax_sum.n_pairs == 20).all() and len(ax_df) == 2 * 160
          and (ax_df[ax_df.level == ax_df.reference_level].diff_cv_macro_f1_vs_ref == 0).all())

    fold_df.to_csv(out / "q4d_fold_scores.csv", index=False)
    summ.to_csv(out / "q4d_grid_summary.csv", index=False)
    ax_df.to_csv(out / "q4d_axis_paired_folds.csv", index=False)
    ax_sum.to_csv(out / "q4d_axis_paired_summary.csv", index=False)
    staged_df.to_csv(out / "q4d_staged_consistency.csv", index=False)
    src.to_csv(out / "q4d_stage_curve_source.csv", index=False)
    oof_out.to_csv(out / "q4d_oof_predictions.csv", index=False, float_format="%.17g")

    oo = pd.read_csv(out / "q4d_oof_predictions.csv", float_precision="round_trip")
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
    check("default + selected OOF files: 2,654 unique rows each; fold scores and mean/SD recomputed", re_ok,
          f"{oo.candidate_id.nunique()} candidates saved")
    re_s = fold_df.groupby("candidate_id").agg(m=("cv_macro_f1", "mean"), s=("cv_macro_f1", lambda q: q.std(ddof=1)),
                                               fm=("fit_macro_f1", "mean"))
    sm = summ.set_index("candidate_id")
    sr_ = src.set_index("candidate_id")
    check("grid summary and figure source table reproduce from the fold table (32 candidates)",
          np.allclose(re_s.loc[sm.index, "m"], sm.cv_macro_f1_mean) and np.allclose(re_s.loc[sm.index, "s"],
                                                                                     sm.cv_macro_f1_sd)
          and np.allclose(re_s.loc[sr_.index, "fm"], sr_.fit_macro_f1_mean)
          and np.allclose(re_s.loc[sr_.index, "m"], sr_.cv_macro_f1_mean))

    sel_rec = {f: {kk: (int(sel[f][kk]) if kk == "n_estimators" else
                        float(sel[f][kk]) if kk != "candidate_id" else sel[f][kk])
                   for kk in ("candidate_id", "n_estimators", "learning_rate", "cv_macro_f1_mean", "cv_macro_f1_sd",
                              "cv_accuracy_mean", "cv_accuracy_sd", "fit_macro_f1_mean", "stages_realized_mean",
                              "total_trees_mean")} for f in FAMILIES}
    draw(src, out / "q4d_stage_curves.png", out / "q4d_stage_curves.pdf", sel_rec)

    def rec(cid):
        r = sm.loc[cid]
        return {"candidate_id": cid, "n_estimators": int(r.n_estimators), "learning_rate": float(r.learning_rate),
                "cv_macro_f1_mean": float(r.cv_macro_f1_mean), "cv_macro_f1_sd": float(r.cv_macro_f1_sd),
                "cv_accuracy_mean": float(r.cv_accuracy_mean), "cv_accuracy_sd": float(r.cv_accuracy_sd),
                "fit_macro_f1_mean": float(r.fit_macro_f1_mean), "stages_realized_mean": float(r.stages_realized_mean),
                "total_trees_mean": float(r.total_trees_mean), "folds_early_stopped": int(r.folds_early_stopped)}
    n_fail = sum(not c["pass"] for c in checks)
    selection = {
        "question": "Q4(d) AdaBoost and Gradient Boosting n_estimators x learning_rate on the 5 saved train folds",
        "frozen": True,
        "command": "python scripts/q4d_boosting.py" + ("" if out == C.OUT_DIR / "q4d" else f" --out-dir {out}"),
        "grid": {"n_estimators": N_EST, "learning_rate": LRS,
                 "fixed": {"adaboost": "AdaBoostClassifier(random_state=463) defaults: depth-1 stump, "
                                       "algorithm='deprecated' (= SAMME in sklearn 1.6)",
                           "gradient_boosting": "GradientBoostingClassifier(random_state=463) defaults: "
                                                "loss='log_loss', max_depth=3, subsample=1.0, n_iter_no_change=None",
                           "sample_weight": None}},
        "n_candidates": len(cands), "n_fits": len(fold_df),
        "rows_used": "train split only (2,654 rows parsed from the raw archive), 5 saved folds; "
                     "validation and final-test inputs/labels not parsed",
        "selection_rule": "per family: highest mean CV Macro-F1; within 1e-12 of the best: fewer n_estimators, "
                          "then smaller learning_rate",
        "selected": {f: rec(sel[f].candidate_id) | {"tied_candidates": tied_by[f], "gap_to_next_best": gap_by[f]}
                     for f in FAMILIES},
        "q4a_default": {f: rec(cand_id(f, **BASELINE[f])) for f in FAMILIES},
        "adaboost_early_stopped_fits": int(ada.early_stopped.sum()),
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"raw_zip": info["raw_sha256"], "student_splits.csv": D.sha256_file(SPLITS),
                          "q4a_oof_predictions.csv": D.sha256_file(Q4A / "q4a_oof_predictions.csv"),
                          "q4a_fold_scores.csv": D.sha256_file(Q4A / "q4a_fold_scores.csv")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                        "matplotlib": matplotlib.__version__},
    }
    with open(out / "q4d_selection_frozen.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.DataFrame(checks).to_csv(out / "q4d_checks.csv", index=False)

    pd.set_option("display.width", 220)
    cols = ["candidate_id", "cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "fit_macro_f1_mean",
            "stages_realized_mean", "total_trees_mean", "folds_early_stopped"]
    for fam in FAMILIES:
        print(f"\n{fam}:\n", summ[summ.family == fam].sort_values(["learning_rate", "n_estimators"])[cols]
              .round(4).to_string(index=False))
    print("\nAxis summary:\n", ax_sum.round(4).to_string(index=False))
    print("\nSelected:", {f: sel[f].candidate_id for f in FAMILIES})
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
