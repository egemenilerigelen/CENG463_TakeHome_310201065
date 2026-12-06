"""Q2(d) class-imbalance analysis: controlled class_weight intervention for LR (C=1).

No model is trained here. The two conditions were already fitted in Q2(b) on the
same 5 saved train folds with the same scaled preprocessing and C=1:
    lr_C1_cwNone       class_weight=None
    lr_C1_cwbalanced   class_weight="balanced" (weights from each fit fold)
Only class_weight differs. This script reads their saved out-of-fold predictions
(outputs/q2b/q2b_oof_predictions.csv, 2,654 train rows) and reports
    * fit-fold class counts and the balanced weights they imply (vs. the Q2(b) fit log)
    * per-fold Macro-F1 / Accuracy, paired balanced - None differences (vs. Q2(b) paired file)
    * POOLED confusion matrices and per-class Precision/Recall/F1/support/n_predicted
      over all 2,654 OOF predictions (labelled "pooled", separate from fold means)
    * per-fold per-class metrics and the None -> balanced prediction transitions
    * a Dropout+Enrolled "risk" summary of the two pooled confusion matrices
      (captured / missed risk, false alerts, total alerts, alert precision)
Validation and final test are not used.

Usage: python scripts/q2d_class_weight.py [--out-dir DIR]   (default: outputs/q2d)
Exit status 1 if any integrity check fails.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_student_with_splits, sha256_file, student_train_folds  # noqa: E402

OUT = C.OUT_DIR / "q2d"
Q2B = C.OUT_DIR / "q2b"
CLASSES = list(C.CLASS_ORDER)
COND = {"cw_None": "lr_C1_cwNone", "cw_balanced": "lr_C1_cwbalanced"}  # "None" alone reads back as NaN
METRICS = ("macro_f1", "accuracy")

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def json_records(frame):
    """DataFrame rows as dicts with missing values as None, so JSON gets null instead of NaN."""
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def per_class(y, p):
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    npred = [int((p == c).sum()) for c in CLASSES]
    ncorrect = [int(((p == c) & (y == c)).sum()) for c in CLASSES]
    return prec, rec, f1, sup, npred, ncorrect


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT, help="output directory (default: outputs/q2d)")
    OUT = ap.parse_args().out_dir
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_student_with_splits()
    tr = df[df.split == "train"].set_index("row_id")
    oof = pd.read_csv(Q2B / "q2b_oof_predictions.csv")[["row_id", "fold", "y_true", *COND.values()]]

    # ---- rows vs. the saved split ------------------------------------------------------
    check("OOF file: 2,654 unique row_ids == train split, no missing prediction in either condition",
          len(oof) == 2654 and oof.row_id.is_unique and set(oof.row_id) == set(tr.index)
          and not oof.isna().any().any())
    s = tr.loc[oof.row_id]
    check("every row has the saved split's fold (cv_fold) and true class (Target)",
          (oof.fold.to_numpy() == s.cv_fold.to_numpy()).all() and (oof.y_true.to_numpy() == s[C.TARGET].to_numpy()).all())
    check("both conditions predict only CLASS_ORDER labels",
          all(set(oof[c]) <= set(CLASSES) for c in COND.values()))

    # ---- fit-fold class counts and balanced weights ----------------------------------------
    fl = pd.read_csv(Q2B / "q2b_fit_log.csv").query("candidate_id == 'lr_C1_cwbalanced'").set_index("fold")
    wrows = []
    for k, fit_ids, eval_ids in student_train_folds(df):
        cnt = tr.loc[fit_ids, C.TARGET].value_counts().reindex(CLASSES)
        w = len(fit_ids) / (len(CLASSES) * cnt.to_numpy())
        logged = np.array([float(x) for x in fl.at[k, "class_weights"].split(";")])
        wrows.append({"fold": k, "n_fit": len(fit_ids), "n_eval": len(eval_ids),
                      **{f"fit_count_{c}": int(cnt[c]) for c in CLASSES},
                      **{f"weight_{c}": w[i] for i, c in enumerate(CLASSES)},
                      **{f"weight_{c}_q2b_log": logged[i] for i, c in enumerate(CLASSES)},
                      "max_abs_diff_vs_q2b_log": float(np.abs(w - logged).max()),
                      "eval_ids_match_oof": set(eval_ids) == set(oof.loc[oof.fold == k, "row_id"])})
    wt = pd.DataFrame(wrows)
    check("balanced weights n_fit / (3 * fit count) == Q2(b) fit log (logged to 6 decimals)",
          (wt.max_abs_diff_vs_q2b_log <= 5e-7).all(), f"max diff={wt.max_abs_diff_vs_q2b_log.max():.1e}")
    check("fold eval rows from student_train_folds == OOF fold membership", wt.eval_ids_match_oof.all())

    # ---- per-fold scores and paired differences --------------------------------------------
    rows, fold_cls = [], []
    for k, part in oof.groupby("fold"):
        r = {"fold": k, "n_eval": len(part)}
        for name, col in COND.items():
            y, p = part.y_true.to_numpy(), part[col].to_numpy()
            r[f"macro_f1_{name}"] = f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)
            r[f"accuracy_{name}"] = accuracy_score(y, p)
            prec, rec, f1, sup, npred, ncor = per_class(y, p)
            for i, c in enumerate(CLASSES):
                fold_cls.append({"fold": k, "condition": name, "class": c, "precision": prec[i], "recall": rec[i],
                                 "f1": f1[i], "support": int(sup[i]), "n_predicted": npred[i], "n_correct": ncor[i]})
        for m in METRICS:
            r[f"{m}_diff_balanced_minus_None"] = r[f"{m}_cw_balanced"] - r[f"{m}_cw_None"]
        rows.append(r)
    folds = pd.DataFrame(rows)
    fold_summary = []
    for m in METRICS:
        for q in ("cw_None", "cw_balanced", "diff_balanced_minus_None"):
            x = folds[f"{m}_{q}"]
            fold_summary.append({"metric": m, "quantity": q, "fold_mean": x.mean(), "fold_sd_sample": x.std(ddof=1),
                                 "min": x.min(), "max": x.max(),
                                 "n_folds_positive": int((x > 0).sum()) if q.startswith("diff") else None,
                                 "n_folds_negative": int((x < 0).sum()) if q.startswith("diff") else None})
    fsum = pd.DataFrame(fold_summary)

    ref = pd.read_csv(Q2B / "q2b_lr_C1_class_weight_paired.csv")
    cols_map = {f"{m}_{q}": f"{m}_{q.replace('cw_', 'cw')}"
                for m in METRICS for q in ("cw_None", "cw_balanced", "diff_balanced_minus_None")}
    max_diff = max(float(np.abs(folds[a].to_numpy() - ref[b].to_numpy()).max()) for a, b in cols_map.items())
    check("per-fold Macro-F1/Accuracy and paired differences == q2b_lr_C1_class_weight_paired.csv",
          (folds.fold.to_numpy() == ref.fold.to_numpy()).all() and max_diff <= 1e-12, f"max |diff|={max_diff:.1e}")
    gs = pd.read_csv(Q2B / "q2b_grid_summary.csv").set_index("candidate_id")
    ok = all(np.isclose(gs.at[cid, f"{m}_mean"], folds[f"{m}_{name}"].mean(), atol=1e-12)
             for name, cid in COND.items() for m in METRICS)
    check("fold means == Q2(b) grid summary means for both conditions", ok)

    # ---- pooled metrics over all 2,654 OOF predictions ---------------------------------------
    y = oof.y_true.to_numpy()
    pooled, pcls, cm_rows = [], [], []
    cms = {}
    for name, col in COND.items():
        p = oof[col].to_numpy()
        cm = confusion_matrix(y, p, labels=CLASSES)
        cms[name] = cm
        pooled.append({"scope": "pooled_oof_2654", "condition": name, "candidate_id": col,
                       "accuracy": accuracy_score(y, p),
                       "macro_f1": f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
                       "n_correct": int(np.trace(cm)), "n_rows": int(cm.sum())})
        prec, rec, f1, sup, npred, ncor = per_class(y, p)
        for i, c in enumerate(CLASSES):
            pcls.append({"scope": "pooled_oof_2654", "condition": name, "class": c, "precision": prec[i],
                         "recall": rec[i], "f1": f1[i], "support": int(sup[i]), "n_predicted": npred[i],
                         "n_correct": ncor[i], "false_positives": npred[i] - ncor[i],
                         "false_negatives": int(sup[i]) - ncor[i]})
            cm_rows.append({"scope": "pooled_oof_2654", "condition": name, "true_class": c,
                            **{f"pred_{q}": int(cm[i, j]) for j, q in enumerate(CLASSES)},
                            "row_total": int(cm[i].sum())})
    pooled, pcls, cmdf = pd.DataFrame(pooled), pd.DataFrame(pcls), pd.DataFrame(cm_rows)

    # change table: balanced - None per class (pooled counts)
    a = pcls[pcls.condition == "cw_None"].set_index("class")
    b = pcls[pcls.condition == "cw_balanced"].set_index("class")
    change = pd.DataFrame({"class": CLASSES})
    for col in ("n_correct", "n_predicted", "false_positives", "false_negatives", "precision", "recall", "f1"):
        change[f"{col}_cw_None"] = a.loc[CLASSES, col].to_numpy()
        change[f"{col}_cw_balanced"] = b.loc[CLASSES, col].to_numpy()
        change[f"{col}_diff"] = change[f"{col}_cw_balanced"] - change[f"{col}_cw_None"]
    change.insert(0, "scope", "pooled_oof_2654")

    # None -> balanced prediction transitions, by true class
    tr_tab = (oof.groupby(["y_true", COND["cw_None"], COND["cw_balanced"]]).size()
              .rename("n").reset_index()
              .rename(columns={"y_true": "true_class", COND["cw_None"]: "pred_cw_None", COND["cw_balanced"]: "pred_cw_balanced"}))
    tr_tab["changed"] = tr_tab.pred_cw_None != tr_tab.pred_cw_balanced
    tr_tab["effect"] = np.select(
        [~tr_tab.changed, tr_tab.pred_cw_balanced == tr_tab.true_class, tr_tab.pred_cw_None == tr_tab.true_class],
        ["unchanged", "fixed (wrong -> right)", "broken (right -> wrong)"], "wrong -> other wrong")

    # ---- consistency checks on pooled tables --------------------------------------------------
    check("pooled confusion matrices total 2,654; row totals == class support",
          all(cms[n].sum() == 2654 for n in COND)
          and (cmdf.row_total.to_numpy() == pcls.support.to_numpy()).all())
    check("pooled Accuracy == trace / 2,654 and == sum of fold correct counts",
          all(np.isclose(np.trace(cms[n]) / 2654, pooled.set_index("condition").at[n, "accuracy"]) for n in COND)
          and all(int(np.trace(cms[n])) == int((folds[f"accuracy_{n}"] * folds.n_eval).round().sum()) for n in COND))
    check("transition table covers 2,654 rows; net change in correct == pooled difference",
          tr_tab.n.sum() == 2654
          and int(tr_tab.loc[tr_tab.effect == "fixed (wrong -> right)", "n"].sum()
                  - tr_tab.loc[tr_tab.effect == "broken (right -> wrong)", "n"].sum())
          == int(change.n_correct_diff.sum()))
    fc = pd.DataFrame(fold_cls)
    check("per-fold per-class counts sum to the pooled counts",
          all((fc[fc.condition == n].groupby("class")[["n_correct", "n_predicted", "support"]].sum()
               .reindex(CLASSES).to_numpy()
               == pcls[pcls.condition == n].set_index("class")[["n_correct", "n_predicted", "support"]]
               .reindex(CLASSES).to_numpy()).all() for n in COND))

    # ---- Dropout+Enrolled "risk" view of the two pooled confusion matrices --------------------
    # risk = true class Dropout or Enrolled; alert = predicted Dropout or Enrolled.
    RISK = ["Dropout", "Enrolled"]
    ri, gi = [CLASSES.index(c) for c in RISK], CLASSES.index("Graduate")
    risk_rows, recount_ok = [], True
    for name, col in COND.items():
        cm = cms[name]
        captured, missed = int(cm[np.ix_(ri, ri)].sum()), int(cm[ri, gi].sum())
        false_alert, grad_ok = int(cm[gi, ri].sum()), int(cm[gi, gi])
        t_risk, p_risk = oof.y_true.isin(RISK).to_numpy(), oof[col].isin(RISK).to_numpy()
        recount_ok &= (captured, missed, false_alert, grad_ok) == (
            int((t_risk & p_risk).sum()), int((t_risk & ~p_risk).sum()),
            int((~t_risk & p_risk).sum()), int((~t_risk & ~p_risk).sum()))
        n_risk, n_grad = captured + missed, false_alert + grad_ok
        risk_rows.append({"scope": "pooled_oof_2654", "condition": name, "candidate_id": col,
                          "risk_classes": "+".join(RISK), "n_true_risk": n_risk, "n_true_graduate": n_grad,
                          "captured_risk": captured, "missed_risk": missed, "risk_recall": captured / n_risk,
                          "false_alerts": false_alert, "false_alert_rate_graduate": false_alert / n_grad,
                          "total_alerts": captured + false_alert,
                          "alert_precision": captured / (captured + false_alert)})
    risk = pd.DataFrame(risk_rows)
    sup = pcls[pcls.condition == "cw_None"].set_index("class").support
    check("risk summary: confusion-matrix counts == row-level recount from the OOF file", recount_ok)
    check("risk summary: captured + missed == Dropout + Enrolled support; false alerts + correct Graduate == "
          "Graduate support; risk + Graduate == 2,654",
          (risk.n_true_risk == int(sup[RISK].sum())).all() and (risk.n_true_graduate == int(sup["Graduate"])).all()
          and ((risk.n_true_risk + risk.n_true_graduate) == 2654).all())

    # ---- write ---------------------------------------------------------------------------------
    risk.to_csv(OUT / "q2d_pooled_risk_summary.csv", index=False)
    wt.to_csv(OUT / "q2d_fold_class_counts_weights.csv", index=False)
    folds.to_csv(OUT / "q2d_fold_paired_scores.csv", index=False)
    fsum.to_csv(OUT / "q2d_fold_summary.csv", index=False)
    fc.to_csv(OUT / "q2d_fold_per_class.csv", index=False)
    pooled.to_csv(OUT / "q2d_pooled_overall.csv", index=False)
    pcls.to_csv(OUT / "q2d_pooled_per_class.csv", index=False)
    cmdf.to_csv(OUT / "q2d_pooled_confusion_matrices.csv", index=False)
    change.to_csv(OUT / "q2d_pooled_change_balanced_minus_None.csv", index=False)
    tr_tab.to_csv(OUT / "q2d_prediction_transitions.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "q2d_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q2(d) class imbalance: controlled class_weight intervention (LR, C=1)",
        "conditions": COND, "fixed": "C=1, scaled preprocessing, lbfgs L2, same 5 saved train folds",
        "source": "outputs/q2b/q2b_oof_predictions.csv (no refit)",
        "rows_used": "2,654 train OOF predictions; validation and final test not used",
        "fold_summary": json_records(fsum), "pooled": json_records(pooled),
        "pooled_risk_summary": json_records(risk),
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"student_splits.csv": sha256_file(C.SPLIT_DIR / "student_splits.csv"),
                          **{f: sha256_file(Q2B / f) for f in ("q2b_oof_predictions.csv", "q2b_fit_log.csv",
                                                                "q2b_lr_C1_class_weight_paired.csv",
                                                                "q2b_grid_summary.csv")}},
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(OUT / "q2d_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False,
                  default=lambda o: None if pd.isna(o) else o)

    pd.set_option("display.width", 220)
    print("\n", wt.round(6).to_string(index=False))
    print("\n", folds.round(4).to_string(index=False))
    print("\n", fsum.round(4).to_string(index=False))
    print("\n", pooled.round(4).to_string(index=False))
    print("\n", cmdf.to_string(index=False))
    print("\n", change.round(4).to_string(index=False))
    print("\n", tr_tab.to_string(index=False))
    print("\n", risk.round(4).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
