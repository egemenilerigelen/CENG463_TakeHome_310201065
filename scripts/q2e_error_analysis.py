"""Q2(e) validation error analysis of the frozen Q2(c) logistic regression.

Candidate: LR C=0.1, class_weight="balanced" (scaled profile), frozen in Q2(b)
from train CV and evaluated in Q2(c). Its 885 validation predictions
(outputs/q2c/q2c_predictions_logreg.csv) are the object of study.

Leakage guards (all asserted, see q2e_checks.csv):
  * final-test rows are dropped right after loading; no test feature or label
    is ever read by the analysis (an external perturbation run confirms this)
  * the pipeline is refitted on the 2,654 train rows only, exactly as in Q2(c),
    and must reproduce the saved Q2(c) predictions and probabilities
  * validation rows are only transformed / described; nothing is tuned on them
  * only the 24 FEATURES_MAIN inputs are analysed (no 2nd-semester, ambiguous-time
    or label-derived field)

Selection rule (fixed before looking at the examples, docs/Q2.md):
  for each of the six (true -> predicted) error pairs, margin = p(pred) - p(true);
  "borderline" = smallest margin, "confident" = largest margin; ties -> smaller row_id.
  -> 12 examples.

Per example: the 24 inputs (codes with UCI labels for course / application mode),
a descriptive approval ratio, probabilities, margin and the three raw fields that
contribute most to logit(pred) - logit(true). Contribution of transformed column j
is (w_pred - w_true)_j * (z_j - zbar_j), zbar = train mean of the transformed column
(an "average training student"; primary, adopted after the self-audit). The z = 0
baseline ("no category" for one-hot / binary) is kept as a secondary column.
One-hot columns are summed per source field.

Group context: count and medians of the 1st-semester fields in every validation
(true x predicted) cell, used to test the hypotheses H1-H3 recorded in docs/Q2.md.

Usage: python scripts/q2e_error_analysis.py
Exit status 1 if any check fails.
"""
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
from ceng463.data import documented_codes, load_student_with_splits, sha256_file  # noqa: E402
from q2b_tuning import FEATURES, make_model  # noqa: E402

OUT = C.OUT_DIR / "q2e"
Q2C_PRED = C.OUT_DIR / "q2c" / "q2c_predictions_logreg.csv"
SELECTED = C.OUT_DIR / "q2b" / "q2b_selected.json"
CLASSES = list(C.CLASS_ORDER)
SEM1 = list(C.TIER_SEM1)
SHORT = {"Curricular units 1st sem (credited)": "s1_credited", "Curricular units 1st sem (enrolled)": "s1_enrolled",
         "Curricular units 1st sem (evaluations)": "s1_evaluations",
         "Curricular units 1st sem (approved)": "s1_approved", "Curricular units 1st sem (grade)": "s1_grade",
         "Curricular units 1st sem (without evaluations)": "s1_without_eval"}
CONTEXT_COLS = ["Admission grade", "Previous qualification (grade)", "Age at enrollment"]
PAIRS = [(t, p) for t in CLASSES for p in CLASSES if t != p]


def run(out_dir=OUT, loader=load_student_with_splits):
    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data: drop final-test rows immediately ------------------------------------
    df = loader()
    n_test = int((df.split == "test").sum())
    df = df[df.split.isin(["train", "val"])].copy()
    check("final-test rows dropped right after loading (analysis frame = train + validation only)",
          set(df.split) == {"train", "val"} and len(df) == 2654 + 885, f"dropped {n_test} test rows")
    by_id = df.set_index("row_id")
    tr_ids = df.loc[df.split == "train", "row_id"].to_numpy()
    va_ids = df.loc[df.split == "val", "row_id"].to_numpy()

    check("analysed inputs == the 24 FEATURES_MAIN fields; no 2nd-semester / ambiguous-time / label field",
          FEATURES == list(C.FEATURES_MAIN) and len(FEATURES) == 24
          and not set(FEATURES) & (set(C.FEATURES_LEAKAGE_ONLY) | set(C.FEATURES_AMBIGUOUS)
                                   | {C.TARGET, "row_id", "split", "cv_fold"}))

    # ---- frozen candidate, refitted on train only ------------------------------------------
    sel = json.loads(SELECTED.read_text(encoding="utf-8"))["selected"]["logreg"]
    check("frozen candidate from q2b_selected.json is LR C=0.1, balanced",
          sel["C"] == 0.1 and sel["class_weight"] == "balanced", sel["candidate_id"])
    model = make_model(sel)
    Xtr, ytr = by_id.loc[tr_ids, FEATURES], by_id.loc[tr_ids, C.TARGET]
    Xva, yva = by_id.loc[va_ids, FEATURES], by_id.loc[va_ids, C.TARGET].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # spurious macOS BLAS matmul flags (see Q1(d))
        model.fit(Xtr, ytr)
    prep, clf = model.named_steps["prep"], model.named_steps["clf"]
    check("pipeline fitted on exactly the 2,654 train rows",
          int(prep.named_transformers_["num"].named_steps["scale"].n_samples_seen_) == 2654
          and list(clf.classes_) == CLASSES)

    Zva = prep.transform(Xva)
    zbar = prep.transform(Xtr).mean(axis=0)                               # train-mean baseline
    dec = np.einsum("ij,kj->ik", Zva, clf.coef_) + clf.intercept_          # BLAS-free logits
    e = np.exp(dec - dec.max(axis=1, keepdims=True))
    P = e / e.sum(axis=1, keepdims=True)
    pred = np.array(CLASSES)[dec.argmax(axis=1)]

    saved = pd.read_csv(Q2C_PRED).set_index("row_id").loc[va_ids]
    check("refit reproduces saved Q2(c) validation predictions (885/885) and probabilities",
          np.array_equal(pred, saved.y_pred.to_numpy()) and np.array_equal(yva, saved.y_true.to_numpy())
          and np.allclose(P, saved[[f"p_{c}" for c in CLASSES]].to_numpy(), rtol=0, atol=1e-12),
          f"max |dp|={np.abs(P - saved[[f'p_{c}' for c in CLASSES]].to_numpy()).max():.1e}")

    # ---- transformed-column -> raw-field map -----------------------------------------------------
    col_field = []
    for name, trans, cols in prep.transformers_:
        if name == "remainder":
            continue
        if name == "nom":
            enc = trans.named_steps["onehot"]
            for c, cats in zip(cols, enc.categories_):
                col_field += [c] * len(cats)
        else:
            col_field += list(cols)
    col_field = np.array(col_field)
    check("every transformed column maps to one of the 24 raw fields",
          len(col_field) == Zva.shape[1] and set(col_field) == set(FEATURES), f"{Zva.shape[1]} columns")

    # ---- validation frame -------------------------------------------------------------------------
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    v = pd.DataFrame({"row_id": va_ids, "y_true": yva, "y_pred": pred,
                      **{f"p_{c}": P[:, i] for i, c in enumerate(CLASSES)}})
    v["p_true"] = P[np.arange(len(v)), v.y_true.map(cls_idx).to_numpy()]
    v["p_pred"] = P[np.arange(len(v)), v.y_pred.map(cls_idx).to_numpy()]
    v["margin"] = v.p_pred - v.p_true
    raw = by_id.loc[va_ids, FEATURES].reset_index(drop=True)
    for c in SEM1:
        v[SHORT[c]] = raw[c].to_numpy()
    for c in CONTEXT_COLS:
        v[c] = raw[c].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        v["s1_approval_ratio"] = np.where(v.s1_enrolled > 0, v.s1_approved / v.s1_enrolled, np.nan)
    v["s1_zero_approved"] = v.s1_approved == 0
    err = v[v.y_true != v.y_pred]
    pair_counts = err.groupby(["y_true", "y_pred"]).size()
    check("284 validation errors in six pairs (D->E 68, D->G 39, E->D 28, E->G 43, G->D 39, G->E 67)",
          len(err) == 284 and [int(pair_counts.get(p, 0)) for p in PAIRS] == [68, 39, 28, 43, 39, 67],
          dict(zip([f"{t[0]}->{p[0]}" for t, p in PAIRS], [int(pair_counts.get(p, 0)) for p in PAIRS])))

    # ---- selection: 2 per pair -----------------------------------------------------------------------
    picks = []
    for t, p in PAIRS:
        g = err[(err.y_true == t) & (err.y_pred == p)]
        b = g.sort_values(["margin", "row_id"], ascending=[True, True]).iloc[0]
        c = g.sort_values(["margin", "row_id"], ascending=[False, True]).iloc[0]
        picks += [(t, p, "borderline", int(b.row_id), len(g)), (t, p, "confident", int(c.row_id), len(g))]
    ids = [x[3] for x in picks]
    # independent re-application of the rule with plain loops
    ok = True
    for t, p, kind, rid, _ in picks:
        g = [(r.margin, r.row_id) for r in err.itertuples() if r.y_true == t and r.y_pred == p]
        m = min(g)[0] if kind == "borderline" else max(g)[0]
        ok &= rid == min(r for mm, r in g if mm == m)
    check("12 distinct validation errors, 2 per pair; rule re-applied independently gives the same rows",
          len(set(ids)) == 12 and set(ids) <= set(err.row_id) and set(ids) <= set(va_ids) and ok, ids)

    # ---- contributions for the selected examples -----------------------------------------------------
    pos = {rid: i for i, rid in enumerate(va_ids)}
    ex_rows, contrib_rows = [], []
    labels = documented_codes()
    contrib_ok = True
    for t, p, kind, rid, n_pair in picks:
        i = pos[rid]
        wdiff = clf.coef_[cls_idx[p]] - clf.coef_[cls_idx[t]]
        by_field = pd.Series(wdiff * (Zva[i] - zbar)).groupby(col_field).sum()      # primary
        by_field0 = pd.Series(wdiff * Zva[i]).groupby(col_field).sum()              # z = 0 baseline
        bdiff = clf.intercept_[cls_idx[p]] - clf.intercept_[cls_idx[t]]
        base_diff = bdiff + float(wdiff @ zbar)          # logit difference of the average training student
        logit_diff = dec[i, cls_idx[p]] - dec[i, cls_idx[t]]
        contrib_ok &= (np.isclose(by_field.sum() + base_diff, logit_diff, atol=1e-10)
                       and np.isclose(by_field0.sum() + bdiff, logit_diff, atol=1e-10) and logit_diff >= 0)
        top = by_field.sort_values(ascending=False)
        top0 = by_field0.sort_values(ascending=False)
        for rank, (f, val) in enumerate(top.items(), 1):
            contrib_rows.append({"row_id": rid, "pair": f"{t}->{p}", "kind": kind, "rank": rank, "field": f,
                                 "contribution_vs_train_mean": val,
                                 "contribution_vs_zero": by_field0[f],
                                 "raw_value": by_id.at[rid, f]})
        r = v.iloc[i]
        ex = {"pair": f"{t}->{p}", "kind": kind, "n_in_pair": n_pair, "row_id": rid, "y_true": t, "y_pred": p,
              **{f"p_{c}": r[f"p_{c}"] for c in CLASSES}, "margin": r.margin,
              "logit_diff_pred_minus_true": logit_diff, "baseline_logit_diff_avg_train_student": base_diff,
              **{f"top{k}_field": top.index[k - 1] for k in (1, 2, 3)},
              **{f"top{k}_contribution": top.iloc[k - 1] for k in (1, 2, 3)},
              **{f"top{k}_field_zero_baseline": top0.index[k - 1] for k in (1, 2, 3)},
              "s1_approval_ratio": r.s1_approval_ratio}
        for f in FEATURES:
            ex[f] = by_id.at[rid, f]
        ex["Course (label)"] = labels["Course"].get(int(by_id.at[rid, "Course"]), "?")
        ex["Application mode (label)"] = labels["Application mode"].get(int(by_id.at[rid, "Application mode"]), "?")
        ex_rows.append(ex)
    check("per-field contributions + baseline difference == logit(pred) - logit(true) >= 0, both baselines (BLAS-free)",
          contrib_ok)
    examples = pd.DataFrame(ex_rows)
    contribs = pd.DataFrame(contrib_rows)

    # ---- group context: validation true x predicted cells ------------------------------------------
    stat_cols = [SHORT[c] for c in SEM1] + ["s1_approval_ratio"] + CONTEXT_COLS
    cells = []
    for t in CLASSES:
        for p in CLASSES:
            g = v[(v.y_true == t) & (v.y_pred == p)]
            row = {"true": t, "pred": p, "correct": t == p, "n": len(g),
                   "share_s1_zero_approved": g.s1_zero_approved.mean() if len(g) else np.nan,
                   "share_s1_enrolled_zero": (g.s1_enrolled == 0).mean() if len(g) else np.nan}
            for c in stat_cols:
                row[f"median_{c}"] = g[c].median()
            row["mean_s1_approval_ratio"] = g.s1_approval_ratio.mean()
            cells.append(row)
    cells = pd.DataFrame(cells)
    check("group cells cover the 885 validation rows; error cells sum to 284",
          cells.n.sum() == 885 and cells.loc[~cells.correct, "n"].sum() == 284)

    hyp_cells = {
        "H1 Dropout->Graduate vs correct Dropout / correct Graduate": [("Dropout", "Graduate"), ("Dropout", "Dropout"),
                                                                        ("Graduate", "Graduate")],
        "H2 Enrolled errors vs the class they are assigned to": [("Enrolled", "Dropout"), ("Dropout", "Dropout"),
                                                                 ("Enrolled", "Enrolled"), ("Enrolled", "Graduate"),
                                                                 ("Graduate", "Graduate")],
        "H3 Dropout/Graduate -> Enrolled vs correct cells": [("Dropout", "Enrolled"), ("Dropout", "Dropout"),
                                                             ("Enrolled", "Enrolled"), ("Graduate", "Enrolled"),
                                                             ("Graduate", "Graduate")],
    }
    keep = ["true", "pred", "n", "median_s1_enrolled", "median_s1_evaluations", "median_s1_approved",
            "median_s1_grade", "median_s1_approval_ratio", "mean_s1_approval_ratio", "share_s1_zero_approved",
            "median_Admission grade"]
    hyp = pd.concat([cells.set_index(["true", "pred"]).loc[cl].reset_index()[keep].assign(hypothesis=h)
                     for h, cl in hyp_cells.items()], ignore_index=True)
    hyp = hyp[["hypothesis"] + keep]

    # ---- write --------------------------------------------------------------------------------------
    examples.to_csv(out_dir / "q2e_selected_examples.csv", index=False)
    contribs.to_csv(out_dir / "q2e_example_contributions.csv", index=False)
    cells.to_csv(out_dir / "q2e_cell_profiles.csv", index=False)
    hyp.to_csv(out_dir / "q2e_hypothesis_tables.csv", index=False)
    err.sort_values(["y_true", "y_pred", "margin", "row_id"]).to_csv(out_dir / "q2e_all_validation_errors.csv",
                                                                      index=False)
    pd.DataFrame(checks).to_csv(out_dir / "q2e_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q2(e) validation error analysis of the frozen LR (C=0.1, balanced)",
        "selection_rule": "per (true->pred) error pair: smallest and largest margin p(pred)-p(true); ties -> smaller row_id",
        "contribution": "(w_pred - w_true)_j * (z_j - train mean_j) summed per raw field (primary); z=0 baseline kept as secondary",
        "rows_used": "fit: 2,654 train rows; analysis: 885 validation rows; final test dropped at load",
        "selected_row_ids": ids, "n_errors": int(len(err)),
        "pair_counts": {f"{t}->{p}": int(pair_counts.get((t, p), 0)) for t, p in PAIRS},
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"student_splits.csv": sha256_file(C.SPLIT_DIR / "student_splits.csv"),
                          "q2c_predictions_logreg.csv": sha256_file(Q2C_PRED),
                          "q2b_selected.json": sha256_file(SELECTED)},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(out_dir / "q2e_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    show = ["pair", "kind", "row_id", "p_Dropout", "p_Enrolled", "p_Graduate", "margin", "top1_field",
            "top2_field", "top3_field"]
    print("\n", examples[show].round(3).to_string(index=False))
    print("\n", examples[["pair", "kind", "row_id"] + SEM1 + CONTEXT_COLS + ["Course (label)", "Application mode (label)"]]
          .to_string(index=False))
    print("\n", hyp.round(3).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return n_fail


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
