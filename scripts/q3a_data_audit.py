"""Q3(a) concrete data audit and leakage-safe preprocessing checks (no regressor is fit).

Data: pinned UCI 165 archive via load_concrete() (sha256 checked) and the saved
membership columns of outputs/splits/concrete_splits.csv
(row_id, mix_group, split_group, split, cv_fold). The saved strength/age columns
of the split file are not read.

Scope of each part
  * Descriptive audit (missing / non-finite cells, zeros, duplicates, target
    summary + histogram, Pearson correlations, 1.5 x IQR outlier flags):
    the 618 TRAIN rows only. Flagged rows and recorded zeros are kept.
  * Group disjointness: membership columns of all 1,030 rows (train / validation /
    test); no feature or target value of a validation or test row is used.
  * Fold-local scaling: an unfitted StandardScaler step for the eight inputs
    (ceng463.preprocess.make_concrete_scaler) is fit on each saved fold's fit rows;
    n_samples_seen_, mean_ and var_ are recomputed directly from those rows.

Usage: python scripts/q3a_data_audit.py [--out-dir DIR]   (default: outputs/q3a)
Exit status 1 if any check fails.
"""
import argparse
import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.exceptions import NotFittedError  # noqa: E402
from sklearn.utils.validation import check_is_fitted  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import (concrete_train_folds, load_concrete, load_concrete_membership,  # noqa: E402
                          sha256_file)
from ceng463.preprocess import make_concrete_scaler  # noqa: E402

FEATS = list(C.CONCRETE_FEATURES)
TARGET = C.CONCRETE_TARGET
FIELDS = FEATS + [TARGET]
UNITS = {**{c: "kg/m^3" for c in C.CONCRETE_COMPONENTS}, "age_days": "day", TARGET: "MPa"}
R_THRESHOLD = 0.70
IQR_K = 1.5
HIST_BIN_MPA = 5.0
# documented in docs/Q1.md / docs/Q3.md (saved split, not recomputed here)
EXPECTED = {"rows": {"train": 618, "val": 206, "test": 206}, "groups": {"train": 188, "val": 64, "test": 63},
            "n_split_groups": 315, "fold_sizes": [129, 124, 115, 115, 135]}

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q3a", help="output directory (default: outputs/q3a)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---- load: membership for all rows, feature values for train rows only ---------------------
    raw = load_concrete()
    mem = load_concrete_membership()
    check("membership file has only the 5 membership columns; row_id 0..1029 unique, one-to-one with raw",
          list(mem.columns) == C.CONCRETE_MEMBERSHIP_COLS and mem.row_id.is_unique
          and sorted(mem.row_id) == list(range(len(raw))) and raw.row_id.tolist() == list(range(len(raw))),
          f"n={len(mem)}")
    orig_target = raw.attrs["original_columns"][-1]
    check("target column strength_mpa is the raw 'compressive strength (MPa)' column",
          TARGET == raw.columns[-1] and "MPa" in orig_target, repr(orig_target.strip()))
    train_ids = mem.loc[mem.split == "train", "row_id"].sort_values().to_numpy()
    tr = (raw.set_index("row_id").loc[train_ids, FIELDS]
          .join(mem.set_index("row_id")[["mix_group", "split_group", "cv_fold"]]).reset_index())
    check("analysis frame = 618 train rows (validation/test feature values not used)",
          len(tr) == 618 and tr.row_id.is_unique and set(tr.row_id) == set(train_ids))

    # ---- 1. missing / non-finite / zeros ----------------------------------------------------------
    audit = []
    for c in FIELDS:
        x = pd.to_numeric(tr[c], errors="coerce")
        audit.append({"field": c, "role": "target" if c == TARGET else "input", "unit": UNITS[c],
                      "dtype": str(raw[c].dtype), "n_rows": len(x), "n_missing": int(x.isna().sum()),
                      "n_nonfinite": int((~np.isfinite(x.to_numpy(dtype=float))).sum()),
                      "n_zero": int((x == 0).sum()), "pct_zero": round(100 * float((x == 0).mean()), 2),
                      "n_distinct": int(x.nunique()), "min": x.min(), "max": x.max()})
    audit = pd.DataFrame(audit)
    check("train: no missing and no non-finite cell in the 8 inputs and the target",
          audit.n_missing.sum() == 0 and audit.n_nonfinite.sum() == 0,
          f"missing={audit.n_missing.sum()} nonfinite={audit.n_nonfinite.sum()}")
    check("train: no negative values; zeros only in components (age and strength > 0)",
          (audit["min"] >= 0).all() and audit.set_index("field").loc[["age_days", TARGET], "n_zero"].sum() == 0)

    # ---- duplicates (train only) ----------------------------------------------------------------
    full_dup_extra = int(tr.duplicated(FIELDS, keep="first").sum())
    full_dup_rows = int(tr.duplicated(FIELDS, keep=False).sum())
    cells = (tr.groupby(["mix_group", "age_days"])
             .agg(n_records=(TARGET, "size"), strength_min=(TARGET, "min"), strength_max=(TARGET, "max"),
                  row_ids=("row_id", lambda s: ";".join(map(str, sorted(s)))), split_group=("split_group", "first"))
             .reset_index())
    cells["strength_range_mpa"] = cells.strength_max - cells.strength_min
    rep = cells[cells.n_records > 1].sort_values(["strength_range_mpa", "mix_group"], ascending=[False, True])
    dup = pd.DataFrame([
        {"quantity": "exact full-row duplicates (8 inputs + target), extra copies", "value": full_dup_extra},
        {"quantity": "rows involved in exact full-row duplicates", "value": full_dup_rows},
        {"quantity": "same mix (mix_group) and same age: cells with >1 record", "value": len(rep)},
        {"quantity": "same mix and same age: extra records", "value": int((rep.n_records - 1).sum())},
        {"quantity": "same mix and same age: cells with different strength (range > 1e-9 MPa)",
         "value": int((rep.strength_range_mpa > 1e-9).sum())},
        {"quantity": "same mix and same age: max strength range (MPa)",
         "value": float(rep.strength_range_mpa.max()) if len(rep) else 0.0},
        {"quantity": "exact mix groups in train", "value": int(tr.mix_group.nunique())},
        {"quantity": "split groups in train", "value": int(tr.split_group.nunique())},
    ])
    check("every same-mix-same-age cell lies in one split_group (repeats stay on one side)",
          tr.groupby(["mix_group", "age_days"]).split_group.nunique().max() == 1)

    # ---- 2. target summary + histogram --------------------------------------------------------
    y = tr[TARGET]
    q = y.quantile([.10, .25, .50, .75, .90])
    tsum = pd.DataFrame([{"field": TARGET, "unit": "MPa", "n": len(y), "mean": y.mean(), "sd_sample": y.std(ddof=1),
                          "min": y.min(), "p10": q[.10], "q1": q[.25], "median": q[.50], "q3": q[.75], "p90": q[.90],
                          "max": y.max(), "skewness": y.skew(), "excess_kurtosis": y.kurt()}])
    edges = np.arange(0, np.ceil(y.max() / HIST_BIN_MPA) * HIST_BIN_MPA + HIST_BIN_MPA / 2, HIST_BIN_MPA)
    counts, _ = np.histogram(y, bins=edges)
    hist = pd.DataFrame({"bin_left_mpa": edges[:-1], "bin_right_mpa": edges[1:], "count": counts})
    check("histogram bins cover all 618 target values", counts.sum() == 618 and edges[0] <= y.min() and edges[-1] >= y.max())
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.hist(y, bins=edges, color="#4C72B0", edgecolor="white")
    ax.axvline(y.mean(), color="#C44E52", ls="-", lw=1.4, label=f"mean {y.mean():.1f}")
    ax.axvline(y.median(), color="#222222", ls="--", lw=1.4, label=f"median {y.median():.1f}")
    ax.set_xlabel("Compressive strength (MPa)")
    ax.set_ylabel("Number of records")
    ax.set_title(f"Concrete training split: target distribution (n = {len(y)}, {HIST_BIN_MPA:g} MPa bins)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "q3a_target_histogram.png", dpi=150, metadata={"Software": None})
    fig.savefig(out / "q3a_target_histogram.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)

    # ---- correlations (train only, Pearson) -----------------------------------------------------
    corr = tr[FEATS].corr(method="pearson")
    iu = np.triu_indices(len(FEATS), k=1)
    pairs = pd.DataFrame({"field_a": [FEATS[i] for i in iu[0]], "field_b": [FEATS[j] for j in iu[1]],
                          "pearson_r": corr.to_numpy()[iu]})
    pairs["abs_r"] = pairs.pearson_r.abs()
    pairs = pairs.sort_values(["abs_r", "field_a", "field_b"], ascending=[False, True, True]).reset_index(drop=True)
    pairs.insert(0, "rank_abs_r", range(1, len(pairs) + 1))
    pairs[f"abs_r_ge_{R_THRESHOLD:.2f}"] = pairs.abs_r >= R_THRESHOLD
    tcorr = pd.DataFrame({"field": FEATS, "pearson_r_with_strength": [tr[c].corr(y) for c in FEATS]})
    tcorr["abs_r"] = tcorr.pearson_r_with_strength.abs()
    tcorr = tcorr.sort_values(["abs_r", "field"], ascending=[False, True]).reset_index(drop=True)
    tcorr.insert(0, "rank_abs_r", range(1, len(tcorr) + 1))
    check("correlation tables: 28 input pairs, 8 input-target values, all finite, symmetric matrix",
          len(pairs) == 28 and len(tcorr) == 8 and np.isfinite(corr.to_numpy()).all()
          and np.allclose(corr, corr.T) and np.isfinite(tcorr.pearson_r_with_strength).all())

    # ---- 1.5 x IQR possible outliers (train only; rows kept) ---------------------------------------
    osum, oflags = [], []
    for c in FIELDS:
        x = tr[c]
        q1, q3 = x.quantile(.25), x.quantile(.75)
        iqr = q3 - q1
        lo, hi = q1 - IQR_K * iqr, q3 + IQR_K * iqr
        low, high = tr[x < lo], tr[x > hi]
        osum.append({"field": c, "unit": UNITS[c], "q1": q1, "q3": q3, "iqr": iqr, "iqr_is_zero": bool(iqr == 0),
                     "lower_fence": lo, "upper_fence": hi, "n_zero": int((x == 0).sum()),
                     "n_below": len(low), "n_above": len(high), "n_flagged": len(low) + len(high)})
        for side, part in (("below", low), ("above", high)):
            for _, r in part.iterrows():
                oflags.append({"row_id": int(r.row_id), "field": c, "value": r[c], "unit": UNITS[c], "side": side,
                               "lower_fence": lo, "upper_fence": hi, "age_days": int(r.age_days),
                               "split_group": int(r.split_group)})
    osum = pd.DataFrame(osum)
    oflags = (pd.DataFrame(oflags).sort_values(["field", "value", "row_id"]).reset_index(drop=True)
              if oflags else pd.DataFrame(columns=["row_id", "field", "value", "unit", "side", "lower_fence",
                                                   "upper_fence", "age_days", "split_group"]))
    check("outlier flags == per-field counts; flagged rows kept (frame still 618 rows)",
          len(oflags) == osum.n_flagged.sum() and len(tr) == 618)

    # ---- 3. group disjointness on membership only ----------------------------------------------
    gsets = {s: set(mem.loc[mem.split == s, "split_group"]) for s in ("train", "val", "test")}
    msets = {s: set(mem.loc[mem.split == s, "mix_group"]) for s in ("train", "val", "test")}
    disj = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        disj.append({"scope": "partition", "set_a": a, "set_b": b,
                     "n_rows_a": int((mem.split == a).sum()), "n_rows_b": int((mem.split == b).sum()),
                     "n_split_groups_a": len(gsets[a]), "n_split_groups_b": len(gsets[b]),
                     "split_group_intersection": len(gsets[a] & gsets[b]),
                     "mix_group_intersection": len(msets[a] & msets[b])})
    n_rows = {s: int((mem.split == s).sum()) for s in ("train", "val", "test")}
    check("partition rows 618/206/206 and split groups 188/64/63 (315 total) as documented",
          n_rows == EXPECTED["rows"] and {s: len(g) for s, g in gsets.items()} == EXPECTED["groups"]
          and mem.split_group.nunique() == EXPECTED["n_split_groups"], f"{n_rows}")
    check("split_group and mix_group intersections between train/val/test are all zero",
          all(d["split_group_intersection"] == 0 and d["mix_group_intersection"] == 0 for d in disj))
    check("every mix_group lies inside exactly one split_group", mem.groupby("mix_group").split_group.nunique().max() == 1)
    check("validation and test rows carry cv_fold == -1; train rows cv_fold in 0..4",
          (mem.loc[mem.split != "train", "cv_fold"] == -1).all()
          and mem.loc[mem.split == "train", "cv_fold"].isin(range(C.N_FOLDS)).all())

    # ---- fold-local scaler -------------------------------------------------------------------
    scaler = make_concrete_scaler()
    try:
        check_is_fitted(scaler)
        unfitted = False
    except NotFittedError:
        unfitted = True
    check("make_concrete_scaler() returns an unfitted step", unfitted)
    trx = tr.set_index("row_id")
    frame = trx[FEATS + [TARGET, "mix_group", "split_group", "cv_fold"]].assign(split="train").reset_index()
    frame = frame.set_index("row_id", drop=False)          # identifier, group, split, fold and target columns present
    fold_rows, cv_seen = [], []
    for k, fit_ids, cv_ids in concrete_train_folds(mem):
        ct = clone(scaler).fit(frame.loc[fit_ids])
        sc = ct.named_transformers_["scale"]
        X = trx.loc[fit_ids, FEATS].to_numpy(dtype=float)
        mu, var = X.mean(axis=0), X.var(axis=0, ddof=0)
        Zcv = ct.transform(frame.loc[cv_ids])
        Zman = (trx.loc[cv_ids, FEATS].to_numpy(dtype=float) - mu) / np.sqrt(var)
        g_fit, g_cv = set(trx.loc[fit_ids, "split_group"]), set(trx.loc[cv_ids, "split_group"])
        m_fit, m_cv = set(trx.loc[fit_ids, "mix_group"]), set(trx.loc[cv_ids, "mix_group"])
        cv_seen.extend(cv_ids)
        fold_rows.append({
            "fold": k, "n_fit": len(fit_ids), "n_cv_val": len(cv_ids),
            "n_split_groups_fit": len(g_fit), "n_split_groups_cv_val": len(g_cv),
            "split_group_intersection": len(g_fit & g_cv), "mix_group_intersection": len(m_fit & m_cv),
            "row_intersection": len(set(fit_ids) & set(cv_ids)),
            "fit_rows_all_train": bool(set(fit_ids) <= set(train_ids)), "cv_rows_all_train": bool(set(cv_ids) <= set(train_ids)),
            "scaler_n_samples_seen": int(np.max(sc.n_samples_seen_)), "n_samples_seen_match": bool(np.all(sc.n_samples_seen_ == len(fit_ids))),
            "max_abs_mean_diff": float(np.abs(sc.mean_ - mu).max()),
            "max_rel_var_diff": float((np.abs(sc.var_ - var) / var).max()),
            "max_abs_transform_diff_cv_val": float(np.abs(Zcv - Zman).max()),
            "scaler_inputs_eq_8_features": list(sc.feature_names_in_) == FEATS and list(ct.get_feature_names_out()) == FEATS,
            "output_shape_cv_val": f"{Zcv.shape[0]}x{Zcv.shape[1]}",
        })
    folds = pd.DataFrame(fold_rows)
    check("fold sizes 129/124/115/115/135 as documented; fit + cv_val = 618 per fold",
          folds.n_cv_val.tolist() == EXPECTED["fold_sizes"] and ((folds.n_fit + folds.n_cv_val) == 618).all(),
          folds.n_cv_val.tolist())
    check("fit vs CV-validation: split_group, mix_group and row intersections are zero in all 5 folds",
          (folds[["split_group_intersection", "mix_group_intersection", "row_intersection"]] == 0).all().all())
    check("fit and CV-validation rows are train rows only", folds.fit_rows_all_train.all() and folds.cv_rows_all_train.all())
    check("CV coverage: each of the 618 train rows is CV-validated exactly once (618/618)",
          len(cv_seen) == 618 and len(set(cv_seen)) == 618 and set(cv_seen) == set(train_ids))
    check("scaler n_samples_seen_ == fit rows; mean_ and var_ (ddof=0) == direct fit-row statistics",
          folds.n_samples_seen_match.all() and (folds.max_abs_mean_diff <= 1e-9).all() and (folds.max_rel_var_diff <= 1e-12).all(),
          f"max |mean diff|={folds.max_abs_mean_diff.max():.1e}, max rel var diff={folds.max_rel_var_diff.max():.1e}")
    check("scaler uses exactly the 8 inputs (row_id, groups, split, fold, target dropped); CV transform == manual",
          folds.scaler_inputs_eq_8_features.all() and (folds.max_abs_transform_diff_cv_val <= 1e-9).all()
          and (folds.output_shape_cv_val.str.endswith("x8")).all())

    # ---- write ---------------------------------------------------------------------------------
    audit.to_csv(out / "q3a_train_field_audit.csv", index=False)
    dup.to_csv(out / "q3a_train_duplicates_summary.csv", index=False)
    rep.to_csv(out / "q3a_train_repeated_mix_age_cells.csv", index=False)
    tsum.to_csv(out / "q3a_target_summary.csv", index=False)
    hist.to_csv(out / "q3a_target_histogram_bins.csv", index=False)
    corr.rename_axis("field").to_csv(out / "q3a_input_correlation_matrix.csv")
    pairs.to_csv(out / "q3a_input_correlation_pairs.csv", index=False)
    tcorr.to_csv(out / "q3a_input_target_correlation.csv", index=False)
    osum.to_csv(out / "q3a_outlier_summary.csv", index=False)
    oflags.to_csv(out / "q3a_outlier_flags.csv", index=False)
    pd.DataFrame(disj).to_csv(out / "q3a_partition_group_disjointness.csv", index=False)
    folds.to_csv(out / "q3a_fold_scaler_checks.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "q3a_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q3(a) concrete data audit, group disjointness and fold-local scaling (no regressor fit)",
        "target": {"column": TARGET, "unit": "MPa", "raw_name": orig_target.strip()},
        "inputs": FEATS, "rows_described": "618 train rows; validation/test only membership columns",
        "rules": {"pearson_threshold_abs_r": R_THRESHOLD, "outlier_rule": f"{IQR_K} x IQR, pandas linear quantiles",
                  "histogram_bin_mpa": HIST_BIN_MPA, "flagged_rows": "kept", "zeros": "kept as absent component"},
        "duplicates": dict(zip(dup.quantity, dup.value)),
        "pairs_abs_r_ge_threshold": pairs[pairs[f"abs_r_ge_{R_THRESHOLD:.2f}"]][["field_a", "field_b", "pearson_r"]].to_dict("records"),
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {C.SOURCES["concrete"]["zip_name"]: sha256_file(C.RAW_DIR / C.SOURCES["concrete"]["zip_name"]),
                          "concrete_splits.csv": sha256_file(C.SPLIT_DIR / "concrete_splits.csv")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
                        "matplotlib": matplotlib.__version__},
    }
    with open(out / "q3a_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    pd.set_option("display.width", 220)
    for t in (audit, dup, tsum, pairs.head(10), tcorr, osum, pd.DataFrame(disj), folds):
        print("\n", t.round(4).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
