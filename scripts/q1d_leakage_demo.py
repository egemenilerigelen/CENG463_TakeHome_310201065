"""Q1(d) controlled temporal-leakage demonstration (deliberately invalid condition).

Two paired conditions on the same 5 saved train folds:
    VALID         FEATURES_MAIN (24 inputs, known at the end of the 1st semester)
    INVALID_SEM2  FEATURES_MAIN + FEATURES_LEAKAGE_ONLY (24 + the six 2nd-semester fields)

Both use the `scaled` preprocessing profile and a fixed L2 logistic regression
(solver='lbfgs', C=1.0, class_weight=None, max_iter=2000, random_state=463),
fixed before the run and recorded in docs/Q1.md. A new Pipeline is built for
each condition and fold, and preprocessing + model are fitted on that fold's
fit rows only.

Data access (scripts/q1_train_data.py): row_id/split/cv_fold of every membership
line; raw inputs (the 24 VALID inputs + the six INVALID_SEM2 additions) and the
raw-vs-membership Target match on the 2,654 training lines only. Validation and
final test inputs and labels are not parsed. Archive and membership file are
hashed as bytes.

Output verification: q1d_oof_predictions.csv is read back after writing; row_id,
fold, y_true and both prediction columns must equal the in-memory record and the
per-fold Macro-F1/Accuracy of both conditions are recomputed from the file
(|diff| <= 1e-12, no relative tolerance). q1d_report.json is written with
allow_nan=False (n_folds_positive is null where not applicable) and re-read with a
strict JSON parser. Any failure stops with exit status 1. An earlier q1d_report.json in the
output directory is removed before new files are written; a failed run writes a report with
status "failed", the failed check names and no summary, so a stale success report never sits
next to CSVs it does not describe.

INVALID_SEM2 exists only for this Q1(d) demonstration; it is not a Q2/Q4/Q5
candidate and its outputs live only in outputs/q1d_leakage/.

Usage: python scripts/q1d_leakage_demo.py [--out-dir DIR]
       (--raw-zip/--membership/--synthetic: controlled copies for tests, see q1cd_negative_checks.py)
Exit status 1 if any integrity check fails.
"""
import argparse
import json
import os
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
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import student_train_folds  # noqa: E402
from ceng463.preprocess import make_preprocessor  # noqa: E402
import q1_train_data as TD  # noqa: E402

OUT = C.OUT_DIR / "q1d_leakage"
PROFILE = "scaled"
LR_PARAMS = dict(solver="lbfgs", C=1.0, class_weight=None, max_iter=2000, random_state=C.SEED)
CONDITIONS = {
    "VALID": list(C.FEATURES_MAIN),
    "INVALID_SEM2": list(C.FEATURES_MAIN) + list(C.FEATURES_LEAKAGE_ONLY),
}
METRICS = ("macro_f1", "accuracy")
ATOL = 1e-12                       # absolute tolerance for file-recomputed metrics; rtol = 0
OOF_COLS = ["row_id", "fold", "y_true", "pred_VALID", "pred_INVALID_SEM2"]

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def write_oof(oof_wide, path):
    """Single write point of the OOF file (tests wrap it to alter the file after writing)."""
    oof_wide.to_csv(path, index=False)


def verify_oof_file(path, oof_wide, scores):
    """Read the written OOF file back; compare with memory and recompute fold metrics from it."""
    back = pd.read_csv(path, dtype={"y_true": str, "pred_VALID": str, "pred_INVALID_SEM2": str})
    mem = oof_wide.reset_index(drop=True)
    same = (list(back.columns) == OOF_COLS and len(back) == len(mem)
            and all(np.array_equal(back[c].to_numpy(), mem[c].to_numpy()) for c in OOF_COLS))
    diffs = {} if list(back.columns) != OOF_COLS or len(back) != len(mem) else \
        {c: int((back[c].to_numpy() != mem[c].to_numpy()).sum()) for c in OOF_COLS}
    check("written OOF file read back: columns, row_id, fold, y_true, pred_VALID, pred_INVALID_SEM2 "
          "identical to the in-memory record", same, f"rows={len(back)}, differing cells={diffs}")
    max_diff, ok = 0.0, set(back.fold) == set(range(C.N_FOLDS))
    for k, part in back.groupby("fold"):
        for cond in CONDITIONS:
            r = scores[(scores.condition == cond) & (scores.fold == k)].iloc[0]
            got = {"macro_f1": f1_score(part.y_true, part[f"pred_{cond}"], labels=C.CLASS_ORDER,
                                        average="macro", zero_division=0),
                   "accuracy": accuracy_score(part.y_true, part[f"pred_{cond}"])}
            for m in METRICS:
                d = abs(got[m] - r[m])
                max_diff = max(max_diff, d)
                ok &= bool(d <= ATOL)
    check(f"fold Macro-F1/Accuracy of both conditions recomputed from the written OOF file "
          f"(atol={ATOL:g}, rtol=0)", ok, f"max|diff|={max_diff:.3g}")
    return same and ok


def json_records(df):
    """DataFrame rows as JSON-safe dicts: missing -> None, integral counts -> int."""
    out = []
    for rec in df.to_dict("records"):
        row = {}
        for key, v in rec.items():
            if v is None or (isinstance(v, float) and np.isnan(v)):
                row[key] = None
            elif key.startswith("n_"):
                row[key] = int(v)
            elif isinstance(v, (np.floating, float)):
                row[key] = float(v)
            else:
                row[key] = v
        out.append(row)
    return out


def _reject_constant(name):
    raise ValueError(f"non-standard JSON constant {name}")


def strict_json_load(text):
    return json.loads(text, parse_constant=_reject_constant)


def write_report(path, report, expect_nfp):
    """Strict JSON (no NaN/Infinity) via a temp file + atomic replace, then strict re-read of the file."""
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    parsed = strict_json_load(text)
    if expect_nfp is not None:
        got = [r["n_folds_positive"] for r in parsed["summary"]]
        if got != expect_nfp or any(type(v) is not type(e) for v, e in zip(got, expect_nfp)):
            raise ValueError(f"n_folds_positive {got} != {expect_nfp}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    if strict_json_load(path.read_text(encoding="utf-8")) != parsed:
        raise ValueError("re-read report differs from the serialised report")


def make_pipeline(features):
    return Pipeline([("prep", make_preprocessor(PROFILE, features)),
                     ("clf", LogisticRegression(**LR_PARAMS))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    TD.add_cli(ap, OUT)
    args = TD.parse_cli(ap, OUT, argv)
    out = args.out_dir
    df, access = TD.load_train_frame(CONDITIONS["INVALID_SEM2"], args.raw_zip, args.membership,
                                     synthetic=args.synthetic)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "q1d_report.json"
    for stale in (report_path, report_path.with_name(report_path.name + ".tmp")):
        if stale.exists():                     # an earlier run's report must not describe this run's CSVs
            stale.unlink()
            print(f"removed earlier {stale.name} before writing new outputs")
    by_id = df.set_index("row_id")
    train_ids = set(df.loc[df.split == "train", "row_id"])

    valid, invalid = CONDITIONS["VALID"], CONDITIONS["INVALID_SEM2"]
    check("VALID inputs == FEATURES_MAIN (24), no 2nd-semester/ambiguous field",
          len(valid) == 24 and not set(valid) & (set(C.FEATURES_LEAKAGE_ONLY) | set(C.FEATURES_AMBIGUOUS)))
    check("INVALID_SEM2 minus VALID == exactly the six FEATURES_LEAKAGE_ONLY fields",
          set(invalid) - set(valid) == set(C.FEATURES_LEAKAGE_ONLY) and len(invalid) == 30
          and set(valid) <= set(invalid), sorted(set(invalid) - set(valid)))
    check("no ambiguous-time / id / label column in INVALID_SEM2",
          not set(invalid) & (set(C.FEATURES_AMBIGUOUS) | {C.TARGET, "row_id", "split", "cv_fold"}))

    fold_rows, oof_parts, input_rows, fit_log = [], [], [], []
    membership = {}
    for cond, feats in CONDITIONS.items():
        for k, fit_ids, eval_ids in student_train_folds(df):
            membership[(cond, k)] = (tuple(fit_ids), tuple(eval_ids))
            Xfit, yfit = by_id.loc[fit_ids, feats], by_id.loc[fit_ids, C.TARGET]
            Xev, yev = by_id.loc[eval_ids, feats], by_id.loc[eval_ids, C.TARGET]
            pipe = make_pipeline(feats)                      # new pipeline per condition x fold
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                pipe.fit(Xfit, yfit)
                pred = pipe.predict(Xev)
            n_conv_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
            # numpy 2.0 + macOS Accelerate BLAS can raise spurious matmul RuntimeWarnings;
            # counted here and the decision values are re-checked without BLAS below.
            n_rt_warn = sum(issubclass(x.category, RuntimeWarning) for x in w)
            prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
            Zev = prep.transform(Xev)
            blas_free = np.einsum("ij,kj->ik", Zev, clf.coef_) + clf.intercept_
            with warnings.catch_warnings(record=True) as w2:   # same spurious flags, counted
                warnings.simplefilter("always")
                dec = clf.decision_function(Zev)
            n_rt_warn += sum(issubclass(x.category, RuntimeWarning) for x in w2)
            numerics_ok = bool(np.isfinite(clf.coef_).all() and np.isfinite(Zev).all()
                               and np.allclose(dec, blas_free, rtol=0, atol=1e-10)
                               and np.array_equal(clf.classes_[blas_free.argmax(axis=1)], pred))

            # fit boundary: transformer + model saw exactly the fit rows
            sc = prep.named_transformers_["num"].named_steps["scale"]
            fit_log.append({"condition": cond, "fold": k, "n_fit": len(fit_ids), "n_eval": len(eval_ids),
                            "scaler_n_samples_seen": int(sc.n_samples_seen_),
                            "lr_n_iter": int(clf.n_iter_.max()), "convergence_warnings": n_conv_warn,
                            "blas_runtime_warnings": n_rt_warn, "numerics_match_blas_free": numerics_ok,
                            "max_abs_coef": float(np.abs(clf.coef_).max()),
                            "classes": ";".join(clf.classes_), "n_model_inputs": int(clf.n_features_in_),
                            "n_raw_inputs": len(prep.feature_names_in_)})
            for pos, col in enumerate(prep.feature_names_in_):
                block = next(n for n, _, cols in prep.transformers_ if n != "remainder" and col in cols)
                input_rows.append({"condition": cond, "fold": k, "position": pos, "raw_input_column": col,
                                   "block": block, "is_2nd_semester": col in C.FEATURES_LEAKAGE_ONLY})

            f1_cls = f1_score(yev, pred, labels=C.CLASS_ORDER, average=None, zero_division=0)
            fold_rows.append({"condition": cond, "fold": k, "n_eval": len(eval_ids),
                              "macro_f1": f1_score(yev, pred, labels=C.CLASS_ORDER, average="macro",
                                                   zero_division=0),
                              "accuracy": accuracy_score(yev, pred),
                              **{f"f1_{c}": v for c, v in zip(C.CLASS_ORDER, f1_cls)}})
            oof_parts.append(pd.DataFrame({"row_id": eval_ids, "fold": k, "condition": cond,
                                           "y_true": yev.to_numpy(), "y_pred": pred}))

    # ---- integrity checks ------------------------------------------------------
    for k in range(C.N_FOLDS):
        same = membership[("VALID", k)] == membership[("INVALID_SEM2", k)]
        check(f"fold {k}: fit and eval row_ids identical across conditions", same)
        fit_ids, eval_ids = membership[("VALID", k)]
        check(f"fold {k}: fit/eval disjoint and from train split only",
              not set(fit_ids) & set(eval_ids) and set(fit_ids) | set(eval_ids) <= train_ids)
    fl = pd.DataFrame(fit_log)
    check("every pipeline fitted on exactly its fit rows (scaler n_samples_seen == n_fit)",
          (fl.scaler_n_samples_seen == fl.n_fit).all())
    check("model class order == CLASS_ORDER", (fl.classes == ";".join(C.CLASS_ORDER)).all())
    check("raw inputs per condition: VALID 24, INVALID_SEM2 30",
          set(fl.loc[fl.condition == "VALID", "n_raw_inputs"]) == {24}
          and set(fl.loc[fl.condition == "INVALID_SEM2", "n_raw_inputs"]) == {30})
    inp = pd.DataFrame(input_rows)
    per_fold_extra = []
    for k in range(C.N_FOLDS):
        v = set(inp[(inp.condition == "VALID") & (inp.fold == k)].raw_input_column)
        i = set(inp[(inp.condition == "INVALID_SEM2") & (inp.fold == k)].raw_input_column)
        per_fold_extra.append(i - v == set(C.FEATURES_LEAKAGE_ONLY) and v <= i)
    check("fitted transformers: INVALID_SEM2 adds only the six 2nd-semester columns in every fold",
          all(per_fold_extra))
    check("2nd-semester columns enter the numeric (scaled) block",
          set(inp[inp.is_2nd_semester].block) == {"num"})
    check("one-hot width identical across conditions within each fold (same fit rows)",
          all(fl[(fl.fold == k)].assign(d=lambda x: x.n_model_inputs - x.n_raw_inputs).d.nunique() == 1
              for k in range(C.N_FOLDS)))
    oof = pd.concat(oof_parts, ignore_index=True)
    for cond in CONDITIONS:
        ids = oof.loc[oof.condition == cond, "row_id"]
        check(f"{cond}: every train row predicted exactly once out-of-fold",
              ids.is_unique and set(ids) == train_ids, len(ids))
    check("coefficients/inputs finite; decision values and predictions match BLAS-free einsum",
          fl.numerics_match_blas_free.all(),
          f"spurious BLAS RuntimeWarnings={int(fl.blas_runtime_warnings.sum())}, "
          f"max|coef|={fl.max_abs_coef.max():.2f}")
    check("no convergence warning", fl.convergence_warnings.sum() == 0,
          f"max n_iter={fl.lr_n_iter.max()} / {LR_PARAMS['max_iter']}")

    # ---- outputs ---------------------------------------------------------------
    scores = pd.DataFrame(fold_rows)
    wide = scores.pivot(index="fold", columns="condition", values=list(METRICS))
    paired = pd.DataFrame({"fold": range(C.N_FOLDS)})
    for m in METRICS:
        paired[f"{m}_VALID"] = wide[(m, "VALID")].to_numpy()
        paired[f"{m}_INVALID_SEM2"] = wide[(m, "INVALID_SEM2")].to_numpy()
        paired[f"{m}_diff_INVALID_minus_VALID"] = paired[f"{m}_INVALID_SEM2"] - paired[f"{m}_VALID"]
    summary = []
    for m in METRICS:
        for col, label in [(f"{m}_VALID", "VALID"), (f"{m}_INVALID_SEM2", "INVALID_SEM2"),
                           (f"{m}_diff_INVALID_minus_VALID", "INVALID_SEM2 - VALID")]:
            x = paired[col]
            summary.append({"metric": m, "quantity": label, "mean": x.mean(), "sd_sample": x.std(ddof=1),
                            "min": x.min(), "max": x.max(), "n_folds": len(x),
                            "n_folds_positive": int((x > 0).sum()) if "-" in label else None})
    summ = pd.DataFrame(summary)

    oof_wide = (oof.pivot(index=["row_id", "fold", "y_true"], columns="condition", values="y_pred")
                .reset_index().rename(columns={"VALID": "pred_VALID", "INVALID_SEM2": "pred_INVALID_SEM2"}))
    oof_wide.columns.name = None
    oof_wide = oof_wide[OOF_COLS].sort_values("row_id")

    scores.to_csv(out / "q1d_fold_scores.csv", index=False)
    paired.to_csv(out / "q1d_paired_differences.csv", index=False)
    summ.to_csv(out / "q1d_summary.csv", index=False)
    write_oof(oof_wide, out / "q1d_oof_predictions.csv")
    file_ok = verify_oof_file(out / "q1d_oof_predictions.csv", oof_wide, scores)

    summary_json = json_records(summ)
    nfp = [r["n_folds_positive"] for r in summary_json]
    expect_nfp = [None if "-" not in r["quantity"]
                  else int((paired[f"{r['metric']}_diff_INVALID_minus_VALID"] > 0).sum()) for r in summary_json]
    try:
        strict_json_load(json.dumps(summary_json, allow_nan=False))
        json_ok = all(type(v) is type(e) for v, e in zip(nfp, expect_nfp))   # int, not 5.0
    except ValueError as e:
        json_ok, nfp = False, f"{nfp} ({e})"
    check("summary records are strict JSON (no NaN/Infinity); n_folds_positive null for the four "
          "condition rows, integer count of positive folds for the two paired-difference rows",
          json_ok and nfp == expect_nfp, nfp)

    inp.to_csv(out / "q1d_input_columns.csv", index=False)
    fl.to_csv(out / "q1d_fit_log.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "q1d_checks.csv", index=False)

    n_fail = sum(not c["pass"] for c in checks)
    failed = [c["check"] for c in checks if not c["pass"]]
    report = {
        "question": "Q1(d) controlled temporal leakage demonstration",
        "status": "passed" if n_fail == 0 else "failed",
        "n_checks": len(checks), "n_failed": n_fail, "failed_checks": failed,
        "conditions": {c: {"n_inputs": len(f), "inputs": f} for c, f in CONDITIONS.items()},
        "added_in_invalid": list(C.FEATURES_LEAKAGE_ONLY),
        "preprocessing_profile": PROFILE,
        "model": {"class": "LogisticRegression (L2)", **{k: v for k, v in LR_PARAMS.items()}},
        "class_order": C.CLASS_ORDER,
        "rows_used": "train split only, 5 saved folds; validation and final test not used",
        "summary": summary_json if file_ok else None,
        "note": "INVALID_SEM2 is a deliberately invalid condition for Q1(d) only; not a Q2/Q4/Q5 candidate.",
        "inputs_sha256": {"student_splits.csv": access["membership"]["sha256"],
                          C.SOURCES["student"]["zip_name"]: access["raw_archive"]["sha256"]},
        "data_access": access,
        "output_verification": {"oof_file": "read back after writing; ids, folds, labels and predictions == "
                                            "memory; fold Macro-F1/Accuracy recomputed from the file",
                                "atol": ATOL, "rtol": 0,
                                "report_json": "allow_nan=False; strict re-read rejects NaN/Infinity"},
        "synthetic_inputs": bool(args.synthetic),
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    if not file_ok:
        report["stop_reason"] = ("written q1d_oof_predictions.csv failed read-back verification; the result "
                                 "CSVs in this directory are not a valid Q1(d) record (summary withheld)")
    try:
        write_report(report_path, report, expect_nfp if file_ok else None)
    except ValueError as e:
        print(f"[FAIL] q1d_report.json strict JSON check: {e}")
        write_report(report_path, {"question": report["question"], "status": "failed",
                                   "n_checks": len(checks), "n_failed": n_fail + 1,
                                   "failed_checks": failed + ["q1d_report.json strict JSON check"],
                                   "stop_reason": f"q1d_report.json strict JSON check: {e}"}, None)
        return 1
    print("[PASS] q1d_report.json strict JSON write and re-read")
    if not file_ok:
        print(f"\nSTOP: written OOF file failed verification; q1d_report.json records status=failed "
              f"({len(checks) - n_fail}/{len(checks)} checks passed)")
        return 1

    pd.set_option("display.width", 200)
    print("\n", paired.round(4).to_string(index=False))
    print("\n", summ.round(4).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
