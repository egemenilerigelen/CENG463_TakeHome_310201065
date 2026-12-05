"""Independent checks on the saved split files. Exits with status 1 if any check fails.

Reads only outputs/splits/*.csv and the raw data, then re-runs the split code to
confirm byte-identical reproduction.

Usage: python scripts/verify_splits.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import concrete_mix_groups, concrete_split_groups, load_concrete, load_student  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_splits as MS  # noqa: E402

OUT = C.SPLIT_DIR
results = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def common_checks(tag, sp, n_raw, group_cols=()):
    ids = sp.row_id
    check(f"{tag}: one row per raw row", len(sp) == n_raw and ids.is_unique
          and set(ids) == set(range(n_raw)), f"n={len(sp)}")
    check(f"{tag}: split labels valid", set(sp.split) == {"train", "val", "test"})
    sets = {s: set(sp.loc[sp.split == s, "row_id"]) for s in ("train", "val", "test")}
    inter = {f"{a}&{b}": len(sets[a] & sets[b]) for a, b in
             [("train", "val"), ("train", "test"), ("val", "test")]}
    check(f"{tag}: splits pairwise disjoint (rows)", all(v == 0 for v in inter.values()), inter)
    tr = sp[sp.split == "train"]
    check(f"{tag}: every train row in exactly one fold",
          tr.cv_fold.between(0, C.N_FOLDS - 1).all() and set(tr.cv_fold) == set(range(C.N_FOLDS)))
    check(f"{tag}: non-train rows have cv_fold == -1", sp.loc[sp.split != "train", "cv_fold"].eq(-1).all())
    for col in group_cols:
        per_group_splits = sp.groupby(col).split.nunique()
        check(f"{tag}: each {col} in exactly one split", per_group_splits.max() == 1,
              f"groups crossing splits={int((per_group_splits > 1).sum())}")
        per_group_folds = tr.groupby(col).cv_fold.nunique()
        check(f"{tag}: each {col} in exactly one train fold", per_group_folds.max() == 1,
              f"groups crossing folds={int((per_group_folds > 1).sum())}")


def main():
    # ---- student -------------------------------------------------------------
    sdf = load_student()
    ssp = pd.read_csv(OUT / "student_splits.csv")
    common_checks("student", ssp, len(sdf))
    merged = ssp.merge(sdf[["row_id", C.TARGET]], on="row_id", suffixes=("", "_raw"))
    check("student: stored Target matches raw", (merged[C.TARGET] == merged[C.TARGET + "_raw"]).all())
    sizes = ssp.split.value_counts().to_dict()
    check("student: sizes 2654/885/885", sizes == {"train": 2654, "val": 885, "test": 885}, sizes)
    ref = sdf[C.TARGET].value_counts(normalize=True)
    worst = 0.0
    for name, part in [*ssp.groupby("split"), *ssp[ssp.cv_fold >= 0].groupby("cv_fold")]:
        p = part[C.TARGET].value_counts(normalize=True).reindex(ref.index, fill_value=0)
        worst = max(worst, float((100 * (p - ref)).abs().max()))
    check("student: class share within 0.25 pp of full data in every split/fold", worst < 0.25,
          f"max dev={worst:.4f} pp")
    feats = [c for c in sdf.columns if c not in ("row_id", C.TARGET)]
    key = sdf[feats].astype(str).agg("|".join, axis=1)
    cross = pd.DataFrame({"key": key, "split": ssp.set_index("row_id").loc[sdf.row_id, "split"].values})
    n_cross = int(cross.groupby("key").split.nunique().gt(1).sum())
    check("student: no identical feature vector appears in two splits", n_cross == 0, f"n={n_cross}")
    for c in C.FEATURES_LEAKAGE_ONLY:
        if c in C.FEATURES_MAIN:
            check("student: 2nd-semester columns excluded from main set", False, c)
            break
    else:
        check("student: 2nd-semester columns excluded from main set", True)
    check("student: ambiguous-time columns excluded from main set",
          not set(C.FEATURES_AMBIGUOUS) & set(C.FEATURES_MAIN))

    # ---- concrete ------------------------------------------------------------
    cdf = load_concrete()
    cdf["mix_group"] = concrete_mix_groups(cdf)
    csp = pd.read_csv(OUT / "concrete_splits.csv")
    common_checks("concrete", csp, len(cdf), group_cols=("mix_group", "split_group"))
    m = csp.merge(cdf[["row_id", "mix_group"]], on="row_id", suffixes=("", "_recomputed"))
    check("concrete: stored mix_group matches recomputed", (m.mix_group == m.mix_group_recomputed).all())
    # identical 7-component vectors must not cross splits/folds (independent of group ids)
    comp_key = cdf[C.CONCRETE_COMPONENTS].round(2).astype(str).agg("|".join, axis=1)
    k = pd.DataFrame({"key": comp_key.values, "split": csp.split.values, "fold": csp.cv_fold.values})
    check("concrete: identical mixes never cross splits", k.groupby("key").split.nunique().max() == 1)
    ktr = k[k.split == "train"]
    check("concrete: identical mixes never cross train folds", ktr.groupby("key").fold.nunique().max() == 1)
    # near-identical mixes (<= tol on all components) never cross splits/folds
    X = cdf[C.CONCRETE_COMPONENTS].round(2).to_numpy()
    D = np.abs(X[:, None, :] - X[None, :, :]).max(axis=2) <= C.CONCRETE_NEAR_DUP_TOL + 1e-9
    split_arr, fold_arr = csp.split.to_numpy(), csp.cv_fold.to_numpy()
    i, j = np.where(np.triu(D, k=1))
    cross_split = int((split_arr[i] != split_arr[j]).sum())
    both_train = (split_arr[i] == "train") & (split_arr[j] == "train")
    cross_fold = int((both_train & (fold_arr[i] != fold_arr[j])).sum())
    check("concrete: near-identical row pairs never cross splits", cross_split == 0,
          f"pairs={len(i)}, crossing={cross_split}")
    check("concrete: near-identical row pairs never cross train folds", cross_fold == 0,
          f"crossing={cross_fold}")
    pct = (100 * csp.split.value_counts(normalize=True)).round(2).to_dict()
    check("concrete: realised row shares within 1 pp of 60/20/20",
          abs(pct["train"] - 60) <= 1 and abs(pct["val"] - 20) <= 1 and abs(pct["test"] - 20) <= 1, pct)

    # ---- determinism: rerun split functions and compare -----------------------
    re_s = MS.student_splits(sdf)
    check("student: rerun reproduces saved split",
          re_s[["row_id", "split", "cv_fold"]].reset_index(drop=True)
          .equals(ssp[["row_id", "split", "cv_fold"]].reset_index(drop=True)))
    cdf["split_group"] = concrete_split_groups(cdf, cdf["mix_group"], C.CONCRETE_NEAR_DUP_TOL)
    re_c = MS.concrete_splits(cdf)
    check("concrete: rerun reproduces saved split",
          re_c[["row_id", "split_group", "split", "cv_fold"]].reset_index(drop=True)
          .equals(csp[["row_id", "split_group", "split", "cv_fold"]].reset_index(drop=True)))

    n_fail = sum(not r["pass"] for r in results)
    with open(OUT / "verification_report.json", "w", encoding="utf-8") as f:
        json.dump({"n_checks": len(results), "n_failed": n_fail, "checks": results}, f, indent=2)
    print(f"\n{len(results) - n_fail}/{len(results)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
