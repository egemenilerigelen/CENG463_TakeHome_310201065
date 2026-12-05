"""Q1(c) fold checks for the leakage-safe preprocessing profiles.

For each profile (scaled / tree / gnb) and each of the 5 saved train folds:
  1. fit the ColumnTransformer on the fit rows (train, cv_fold != k) only;
  2. check that medians, most-frequent values, one-hot categories and scaler
     mean/variance equal the values recomputed from the fit rows alone
     (and record how many differ from the all-train value as a control);
  3. transform a copy of the evaluation fold (cv_fold == k) under stress:
       - first-semester block set to NaN + every nominal column an unseen code
       - every binary flag set to NaN (extra)
     and check that the output is finite, keeps the fold's column count and
     maps the stressed cells to the fit-row statistics / all-zero one-hot rows;
  4. check that transforming does not change any fitted statistic.

Data access (scripts/q1_train_data.py): row_id/split/cv_fold of every membership
line; raw inputs (the 24 FEATURES_MAIN columns) and the raw-vs-membership Target
match on the 2,654 training lines only. Validation/test inputs and labels are not
parsed. The raw archive and membership file are hashed as bytes. No model is trained.

Usage: python scripts/check_preprocessing.py [--out-dir DIR]
       (--raw-zip/--membership/--synthetic: controlled copies for tests, see q1cd_negative_checks.py)
Outputs: <out-dir>/q1c_fold_checks.csv, q1c_fold_summary.csv, q1c_feature_names.csv,
         q1c_report.json (default outputs/preprocessing). Exit status 1 if any check fails.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import student_train_folds  # noqa: E402
from ceng463.preprocess import PROFILE_MODELS, PROFILES, feature_blocks, make_preprocessor  # noqa: E402
import q1_train_data as TD  # noqa: E402

OUT = C.OUT_DIR / "preprocessing"
UNSEEN_CODE = 99999          # not a documented code in any nominal column
FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)
SEM1 = list(C.TIER_SEM1)

rows = []


def check(profile, fold, name, ok, detail=""):
    rows.append({"profile": profile, "fold": fold, "check": name, "pass": bool(ok), "detail": str(detail)})
    if not ok:
        print(f"[FAIL] {profile} fold {fold}: {name} {detail}")


def mode_smallest(s: pd.Series):
    """Most frequent value; ties go to the smallest value (SimpleImputer's rule)."""
    vc = s.value_counts()
    return min(vc.index[vc == vc.max()])


def block_slices(ct):
    """Output column slice of each named transformer."""
    return {name: sl for name, sl in ct.output_indices_.items() if name != "remainder"}


def global_checks(df):
    tr = df[df.split == "train"]
    check("all", -1, "feature list is FEATURES_MAIN (24 columns)", len(FEATURES) == 24 and
          len(set(FEATURES)) == 24, len(FEATURES))
    banned = set(C.FEATURES_LEAKAGE_ONLY) | set(C.FEATURES_AMBIGUOUS) | {C.TARGET, "row_id", "split", "cv_fold"}
    check("all", -1, "no 2nd-semester / ambiguous / id / label column in inputs",
          not banned & set(FEATURES))
    sizes = {k: len(v) for k, v in BLOCKS.items()}
    check("all", -1, "block sizes numeric+ordinal 10, nominal 9, binary 5",
          sizes == {"numeric": 10, "nominal": 9, "binary": 5}, sizes)
    check("all", -1, "raw training features contain no NaN (only stress copies do)",
          int(tr[FEATURES].isna().sum().sum()) == 0)
    check("all", -1, "UNSEEN_CODE absent from every training nominal column",
          not any((tr[c] == UNSEEN_CODE).any() for c in BLOCKS["nominal"]))
    seen = set()
    for k, fit_ids, eval_ids in student_train_folds(df):
        check("all", k, "fit and eval rows disjoint", not set(fit_ids) & set(eval_ids))
        check("all", k, "fit/eval rows all from train split",
              set(fit_ids) | set(eval_ids) == set(tr.row_id))
        seen |= set(eval_ids)
    check("all", -1, "eval folds partition the train split", seen == set(tr.row_id), len(seen))
    for p in PROFILES:
        ct = make_preprocessor(p)
        pipe = Pipeline([("prep", ct)])
        cl = clone(pipe)
        check(p, -1, "clone() of Pipeline([('prep', ct)]) keeps params",
              cl.get_params()["prep__remainder"] == "drop"
              and repr(cl.named_steps["prep"]) == repr(ct))


def stats_checks(p, k, ct, Xfit, Xall_train):
    """Fitted statistics come from the fit rows only."""
    num = ct.named_transformers_["num"]
    cols = BLOCKS["numeric"]
    med_fit = Xfit[cols].median().to_numpy()
    med_all = Xall_train[cols].median().to_numpy()
    stat = num.named_steps["impute"].statistics_
    check(p, k, "numeric medians == fit-row medians", np.array_equal(stat, med_fit),
          f"cols differing from all-train median={int((med_fit != med_all).sum())}/{len(cols)}")
    info = {"median_cols_differing_from_all_train": int((med_fit != med_all).sum())}
    if "scale" in num.named_steps:
        sc = num.named_steps["scale"]
        mu_fit, var_fit = Xfit[cols].mean().to_numpy(), Xfit[cols].var(ddof=0).to_numpy()
        mu_all = Xall_train[cols].mean().to_numpy()
        ok = (np.allclose(sc.mean_, mu_fit, rtol=0, atol=1e-10) and np.allclose(sc.var_, var_fit, rtol=1e-12, atol=1e-10)
              and sc.n_samples_seen_ == len(Xfit))
        check(p, k, "scaler mean/var == fit-row mean/var, n_samples_seen == n_fit", ok,
              f"max|mean_fit-mean_alltrain|={np.abs(mu_fit - mu_all).max():.4g}")
        check(p, k, "control: scaler mean differs from all-train mean",
              not np.allclose(sc.mean_, mu_all, rtol=0, atol=1e-10))
        info["max_abs_mean_diff_vs_all_train"] = float(np.abs(mu_fit - mu_all).max())
    if "nom" in ct.named_transformers_:
        nom = ct.named_transformers_["nom"]
        modes = [mode_smallest(Xfit[c]) for c in BLOCKS["nominal"]]
        check(p, k, "nominal most-frequent == fit-row modes",
              np.array_equal(nom.named_steps["impute"].statistics_, np.array(modes)))
        cats = nom.named_steps["onehot"].categories_
        ok = all(np.array_equal(cat, np.sort(Xfit[c].unique())) for cat, c in zip(cats, BLOCKS["nominal"]))
        eval_only = sum(len(set(Xall_train[c]) - set(Xfit[c])) for c in BLOCKS["nominal"])
        check(p, k, "one-hot categories == codes seen in fit rows", ok,
              f"train codes absent from fit rows (unknown at eval)={eval_only}")
        info["onehot_codes_only_in_eval_fold"] = eval_only
    if "bin" in ct.named_transformers_:
        b = ct.named_transformers_["bin"]
        modes = [mode_smallest(Xfit[c]) for c in BLOCKS["binary"]]
        check(p, k, "binary most-frequent == fit-row modes",
              np.array_equal(b.named_steps["impute"].statistics_, np.array(modes)))
    return info


def leaky_control(p, k, Xfit, Xeval):
    """Negative control: a transformer fitted on fit+eval rows must FAIL the fit-row test.

    Shows the statistics checks above can detect leakage instead of passing trivially.
    """
    leaky = make_preprocessor(p).fit(pd.concat([Xfit, Xeval]))
    num = leaky.named_transformers_["num"]
    cols = BLOCKS["numeric"]
    if "scale" in num.named_steps:
        caught = not np.allclose(num.named_steps["scale"].mean_, Xfit[cols].mean().to_numpy(), rtol=0, atol=1e-10)
    else:
        caught = not np.array_equal(num.named_steps["impute"].statistics_, Xfit[cols].median().to_numpy())
    check(p, k, "negative control: fit on fit+eval rows is detected by the stats check", caught)


def fitted_state(ct):
    out = {}
    for name, pipe in ct.named_transformers_.items():
        if name == "remainder":
            continue
        for step, est in pipe.named_steps.items():
            for attr in ("statistics_", "mean_", "var_"):
                if hasattr(est, attr):
                    out[f"{name}.{step}.{attr}"] = np.array(getattr(est, attr), copy=True)
            if hasattr(est, "categories_"):
                out[f"{name}.{step}.categories_"] = [c.copy() for c in est.categories_]
    return out


def same_state(a, b):
    if a.keys() != b.keys():
        return False
    for key in a:
        if isinstance(a[key], list):
            if any(not np.array_equal(x, y) for x, y in zip(a[key], b[key])):
                return False
        elif not np.array_equal(a[key], b[key]):
            return False
    return True


def stress_checks(p, k, ct, Xeval):
    sl = block_slices(ct)
    n_out = len(ct.get_feature_names_out())
    clean = ct.transform(Xeval)
    check(p, k, "clean eval transform finite, n_cols == n_feature_names",
          np.isfinite(clean).all() and clean.shape[1] == n_out, clean.shape)

    # identity of unscaled blocks -> raw zeros and raw values preserved
    if p in ("tree", "gnb"):
        ok = np.array_equal(clean[:, sl["num"]], Xeval[BLOCKS["numeric"]].to_numpy(dtype=float))
        n_zero = int((Xeval[BLOCKS["numeric"]] == 0).to_numpy().sum())
        check(p, k, "unscaled numeric output == raw values (zeros kept)", ok, f"raw zeros={n_zero}")
    else:
        sc = ct.named_transformers_["num"].named_steps["scale"]
        back = clean[:, sl["num"]] * sc.scale_ + sc.mean_
        ok = np.allclose(back, Xeval[BLOCKS["numeric"]].to_numpy(dtype=float), atol=1e-8)
        zero_mask = (Xeval[BLOCKS["numeric"]] == 0).to_numpy()
        check(p, k, "scaled numeric inverts to raw values (zeros kept, not imputed)", ok,
              f"raw zeros={int(zero_mask.sum())}")
    if "bin" in sl:
        check(p, k, "binary output == raw 0/1", np.array_equal(clean[:, sl["bin"]],
                                                           Xeval[BLOCKS["binary"]].to_numpy(dtype=float)))

    before = fitted_state(ct)
    results = {"n_out_cols": n_out}

    # scenario A: first-semester block NaN + every nominal column an unseen code
    Xa = Xeval.copy()
    Xa[SEM1] = np.nan
    for c in BLOCKS["nominal"]:
        Xa[c] = UNSEEN_CODE
    A = ct.transform(Xa)
    check(p, k, "A: output finite", np.isfinite(A).all(), f"n_nonfinite={int((~np.isfinite(A)).sum())}")
    check(p, k, "A: same column count as fit/clean transform", A.shape[1] == clean.shape[1] == n_out,
          f"{A.shape[1]} vs {clean.shape[1]}")
    num = ct.named_transformers_["num"]
    idx = [BLOCKS["numeric"].index(c) for c in SEM1]
    med = num.named_steps["impute"].statistics_[idx]
    if "scale" in num.named_steps:
        sc = num.named_steps["scale"]
        med = (med - sc.mean_[idx]) / sc.scale_[idx]
    got = A[:, sl["num"]][:, idx]
    check(p, k, "A: NaN first-semester cells -> fit-row median (scaled if profile scales)",
          np.allclose(got, np.broadcast_to(med, got.shape), atol=1e-12))
    other = [i for i in range(len(BLOCKS["numeric"])) if i not in idx]
    check(p, k, "A: untouched numeric columns unchanged", np.array_equal(A[:, sl["num"]][:, other],
                                                                         clean[:, sl["num"]][:, other]))
    if "nom" in sl:
        check(p, k, "A: unseen nominal code -> all-zero one-hot rows", np.all(A[:, sl["nom"]] == 0),
              f"one-hot cols={sl['nom'].stop - sl['nom'].start}")
        check(p, k, "A: clean eval rows have exactly 9 or fewer active one-hot cells",
              (clean[:, sl["nom"]].sum(axis=1) <= 9).all())

    # scenario B (extra): every binary flag NaN
    if "bin" in sl:
        Xb = Xeval.copy()
        Xb[BLOCKS["binary"]] = np.nan
        B = ct.transform(Xb)
        modes = ct.named_transformers_["bin"].named_steps["impute"].statistics_
        check(p, k, "B: binary NaN -> fit-row mode, output finite, same column count",
              np.isfinite(B).all() and B.shape[1] == n_out
              and np.array_equal(B[:, sl["bin"]], np.broadcast_to(modes, (len(Xb), len(modes)))))

    check(p, k, "fitted statistics unchanged after all transforms", same_state(before, fitted_state(ct)))
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    TD.add_cli(ap, OUT)
    args = TD.parse_cli(ap, OUT, argv)
    out = args.out_dir
    df, access = TD.load_train_frame(FEATURES, args.raw_zip, args.membership, synthetic=args.synthetic)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "q1c_report.json").exists():        # an earlier run's report must not outlive a crashed rerun
        (out / "q1c_report.json").unlink()
    global_checks(df)
    by_id = df.set_index("row_id")
    Xall_train = df.loc[df.split == "train", FEATURES]
    summary, names = [], []
    for p in PROFILES:
        for k, fit_ids, eval_ids in student_train_folds(df):
            Xfit, Xeval = by_id.loc[fit_ids, FEATURES], by_id.loc[eval_ids, FEATURES]
            ct = make_preprocessor(p)
            Z = ct.fit_transform(Xfit)
            check(p, k, "fit transform finite and column count stable", np.isfinite(Z).all()
                  and Z.shape[1] == len(ct.get_feature_names_out()))
            check(p, k, "transformer sees exactly the 24 main inputs",
                  list(ct.feature_names_in_) == FEATURES, len(ct.feature_names_in_))
            info = stats_checks(p, k, ct, Xfit, Xall_train)
            leaky_control(p, k, Xfit, Xeval)
            info.update(stress_checks(p, k, ct, Xeval))
            sl = block_slices(ct)
            summary.append({"profile": p, "fold": k, "n_fit": len(fit_ids),
                            "n_eval": len(eval_ids), "n_out_cols": info["n_out_cols"],
                            **{f"cols_{b}": s.stop - s.start for b, s in sl.items()},
                            **{key: v for key, v in info.items() if key != "n_out_cols"}})
            names += [{"profile": p, "fold": k, "position": i, "feature": f}
                      for i, f in enumerate(ct.get_feature_names_out())]

    checks = pd.DataFrame(rows)
    checks.to_csv(out / "q1c_fold_checks.csv", index=False)
    summ = pd.DataFrame(summary)
    for c in summ.columns:
        if summ[c].dtype == float and summ[c].dropna().mod(1).eq(0).all():
            summ[c] = summ[c].astype("Int64")
    summ.to_csv(out / "q1c_fold_summary.csv", index=False)
    pd.DataFrame(names).to_csv(out / "q1c_feature_names.csv", index=False)

    n_fail = int((~checks["pass"]).sum())
    col_range = summ.groupby("profile").n_out_cols.agg(["min", "max"]).to_dict("index")
    report = {
        "question": "Q1(c) leakage-safe preprocessing",
        "n_checks": len(checks), "n_failed": n_fail,
        "profiles": {p: {"models": PROFILE_MODELS[p], "n_out_cols_min": int(col_range[p]["min"]),
                         "n_out_cols_max": int(col_range[p]["max"])} for p in PROFILES},
        "blocks": BLOCKS,
        "stress": {"A": "first-semester block NaN + every nominal column set to code "
                        f"{UNSEEN_CODE} (unseen)", "B": "every binary flag NaN"},
        "rows_used": "train split only for feature checks and preprocessing (5 saved folds)",
        "inputs_sha256": {"student_splits.csv": access["membership"]["sha256"],
                          C.SOURCES["student"]["zip_name"]: access["raw_archive"]["sha256"]},
        "data_access": access,
        "synthetic_inputs": bool(args.synthetic),
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open(out / "q1c_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    print(summ[["profile", "fold", "n_fit", "n_eval", "n_out_cols"]].to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
