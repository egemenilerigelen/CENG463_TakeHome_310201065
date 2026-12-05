"""Fixed train/validation/test partitions and 5 training folds for both datasets.

Student (Q1, Q2, Q4, Q5): stratified 60/20/20 by Target, then StratifiedKFold(5)
on the training part. Also quantifies class-proportion deviation of ordinary vs
stratified sampling over 30 seeds (Q1b).

Concrete (Q3): group-aware ~60/20/20 by `split_group` (near-identical mix
clusters, each containing whole exact mix groups), then GroupKFold(5) on train.

Usage: python scripts/make_splits.py
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import (concrete_mix_groups, concrete_split_groups, load_concrete,  # noqa: E402
                          load_student, sha256_file)

OUT = C.SPLIT_DIR
N_SEEDS_Q1B = 30
SPLITS = ["train", "val", "test"]


# ----------------------------------------------------------------------------
# Student
# ----------------------------------------------------------------------------
def three_way(y, seed, stratify):
    """Two-stage 60/20/20 split of positional indices. Returns dict split -> np.array."""
    idx = np.arange(len(y))
    f_tr, f_va, f_te = C.SPLIT_FRACTIONS
    dev, te = train_test_split(idx, test_size=f_te, random_state=seed, shuffle=True,
                               stratify=y if stratify else None)
    tr, va = train_test_split(dev, test_size=f_va / (f_tr + f_va), random_state=seed, shuffle=True,
                              stratify=y[dev] if stratify else None)
    return {"train": np.sort(tr), "val": np.sort(va), "test": np.sort(te)}


def student_splits(df):
    y = df[C.TARGET].to_numpy()
    parts = three_way(y, C.SEED, stratify=True)
    out = pd.DataFrame({"row_id": df["row_id"], "split": "", "cv_fold": -1, C.TARGET: y})
    for name, ix in parts.items():
        out.loc[ix, "split"] = name
    tr = parts["train"]
    skf = StratifiedKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (_, va_pos) in enumerate(skf.split(tr, y[tr])):
        out.loc[tr[va_pos], "cv_fold"] = k
    return out


def class_table(splits):
    rows = []
    groups = [(s, splits[splits.split == s]) for s in SPLITS]
    groups += [(f"train_fold{k}", splits[splits.cv_fold == k]) for k in range(C.N_FOLDS)]
    groups.append(("all", splits))
    for name, part in groups:
        vc = part[C.TARGET].value_counts().reindex(C.CLASS_ORDER, fill_value=0)
        r = {"subset": name, "n": len(part)}
        for c in C.CLASS_ORDER:
            r[f"n_{c}"] = int(vc[c])
        for c in C.CLASS_ORDER:
            r[f"pct_{c}"] = round(100 * vc[c] / len(part), 3)
        rows.append(r)
    return pd.DataFrame(rows)


def stratified_vs_random(df):
    """Q1b: class-proportion deviation (percentage points) from the full-data proportions."""
    y = df[C.TARGET].to_numpy()
    ref = pd.Series(y).value_counts(normalize=True).reindex(C.CLASS_ORDER)
    rows = []
    for i in range(N_SEEDS_Q1B):
        seed = C.SEED + i
        for method, strat in (("ordinary_random", False), ("stratified", True)):
            parts = three_way(y, seed, strat)
            for split, ix in parts.items():
                p = pd.Series(y[ix]).value_counts(normalize=True).reindex(C.CLASS_ORDER, fill_value=0)
                dev = 100 * (p - ref)
                r = {"seed": seed, "method": method, "split": split, "n": len(ix)}
                r.update({f"dev_pp_{c}": round(dev[c], 4) for c in C.CLASS_ORDER})
                r["max_abs_dev_pp"] = round(dev.abs().max(), 4)
                rows.append(r)
    per_seed = pd.DataFrame(rows)
    summ = (per_seed.groupby(["method", "split"])["max_abs_dev_pp"]
            .agg(mean="mean", std="std", median="median", max="max").round(4).reset_index())
    enr = (per_seed.assign(abs_enrolled=per_seed["dev_pp_Enrolled"].abs())
           .groupby(["method", "split"])["abs_enrolled"].agg(enrolled_mean_abs_dev_pp="mean",
                                                            enrolled_max_abs_dev_pp="max").round(4))
    return per_seed, summ.merge(enr.reset_index(), on=["method", "split"])


def unseen_categories(df, splits):
    rows = []
    tr_mask = splits.split.eq("train").to_numpy()
    for col in C.NOMINAL:
        train_cats = set(df.loc[tr_mask, col])
        for s in ("val", "test"):
            m = splits.split.eq(s).to_numpy()
            unseen = sorted(set(df.loc[m, col]) - train_cats)
            rows.append({"column": col, "evaluated_on": s, "n_unseen_codes": len(unseen),
                         "n_rows_with_unseen": int(df.loc[m, col].isin(unseen).sum()),
                         "unseen_codes": ";".join(map(str, unseen))})
        for k in range(C.N_FOLDS):
            fit = tr_mask & splits.cv_fold.ne(k).to_numpy()
            ev = splits.cv_fold.eq(k).to_numpy()
            unseen = sorted(set(df.loc[ev, col]) - set(df.loc[fit, col]))
            rows.append({"column": col, "evaluated_on": f"train_fold{k}", "n_unseen_codes": len(unseen),
                         "n_rows_with_unseen": int(df.loc[ev, col].isin(unseen).sum()),
                         "unseen_codes": ";".join(map(str, unseen))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Concrete
# ----------------------------------------------------------------------------
def concrete_splits(df):
    """Shuffle split groups with the seed; fill test then validation up to their
    row targets (a group is skipped if it would overshoot), the rest is train."""
    sizes = df.groupby("split_group").size()
    rng = np.random.RandomState(C.SEED)
    order = rng.permutation(sizes.index.to_numpy())
    n = len(df)
    target = {"test": round(C.SPLIT_FRACTIONS[2] * n), "val": round(C.SPLIT_FRACTIONS[1] * n)}
    filled = {"test": 0, "val": 0}
    assign = {}
    for g in order:
        size = int(sizes[g])
        for s in ("test", "val"):
            if filled[s] + size <= target[s]:
                assign[g] = s
                filled[s] += size
                break
        else:
            assign[g] = "train"
    out = df[["row_id", "mix_group", "split_group"]].copy()
    out["split"] = df["split_group"].map(assign)
    out["cv_fold"] = -1
    tr = np.where(out.split.eq("train"))[0]
    gkf = GroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (_, va_pos) in enumerate(gkf.split(tr, groups=df["split_group"].to_numpy()[tr])):
        out.iloc[tr[va_pos], out.columns.get_loc("cv_fold")] = k
    out[C.CONCRETE_TARGET] = df[C.CONCRETE_TARGET]
    out["age_days"] = df["age_days"]
    return out


def concrete_summary(sp):
    rows = []
    subsets = [(s, sp[sp.split == s]) for s in SPLITS]
    subsets += [(f"train_fold{k}", sp[sp.cv_fold == k]) for k in range(C.N_FOLDS)]
    subsets.append(("all", sp))
    for name, part in subsets:
        y = part[C.CONCRETE_TARGET]
        rows.append({
            "subset": name, "n_rows": len(part), "pct_rows": round(100 * len(part) / len(sp), 2),
            "n_mix_groups": part.mix_group.nunique(), "n_split_groups": part.split_group.nunique(),
            "strength_mean": round(y.mean(), 3), "strength_std": round(y.std(), 3),
            "strength_p10": round(y.quantile(.1), 3), "strength_median": round(y.median(), 3),
            "strength_p90": round(y.quantile(.9), 3),
            "pct_age_le7": round(100 * part.age_days.le(7).mean(), 2),
            "pct_age_28": round(100 * part.age_days.eq(28).mean(), 2),
            "pct_age_ge90": round(100 * part.age_days.ge(90).mean(), 2),
            "max_group_rows": int(part.groupby("split_group").size().max()),
        })
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- student ---------------------------------------------------------------
    sdf = load_student()
    ssp = student_splits(sdf)
    ssp.to_csv(OUT / "student_splits.csv", index=False)
    ct = class_table(ssp)
    ct.to_csv(OUT / "student_class_counts_by_subset.csv", index=False)
    per_seed, q1b = stratified_vs_random(sdf)
    per_seed.to_csv(OUT / "q1b_stratified_vs_random_per_seed.csv", index=False)
    q1b.to_csv(OUT / "q1b_stratified_vs_random_summary.csv", index=False)
    unseen = unseen_categories(sdf, ssp)
    unseen.to_csv(OUT / "student_unseen_categories.csv", index=False)

    # ---- concrete ------------------------------------------------------------
    cdf = load_concrete()
    cdf["mix_group"] = concrete_mix_groups(cdf)
    cdf["split_group"] = concrete_split_groups(cdf, cdf["mix_group"], C.CONCRETE_NEAR_DUP_TOL)
    csp = concrete_splits(cdf)
    csp.to_csv(OUT / "concrete_splits.csv", index=False)
    cs = concrete_summary(csp)
    cs.to_csv(OUT / "concrete_split_summary.csv", index=False)

    # counterfactual: same procedure with exact mix groups only (user's minimum rule)
    alt = concrete_splits(cdf.assign(split_group=cdf["mix_group"]))
    X = cdf[C.CONCRETE_COMPONENTS].round(2).to_numpy()
    near = np.abs(X[:, None, :] - X[None, :, :]).max(axis=2) <= C.CONCRETE_NEAR_DUP_TOL + 1e-9
    exact = (X[:, None, :] == X[None, :, :]).all(axis=2)
    i, j = np.where(np.triu(near & ~exact, k=1))
    a = alt.split.to_numpy()
    counterfactual = {
        "near_identical_non_exact_row_pairs": int(len(i)),
        "pairs_crossing_splits_if_exact_groups_only": int((a[i] != a[j]).sum()),
        "pairs_crossing_splits_with_split_group": int((csp.split.to_numpy()[i] != csp.split.to_numpy()[j]).sum()),
    }

    manifest = {
        "seed": C.SEED,
        "fractions_train_val_test": C.SPLIT_FRACTIONS,
        "n_folds": C.N_FOLDS,
        "student": {
            "method": "two-stage sklearn train_test_split, stratify=Target (test 20%, then val 25% of rest); "
                      "StratifiedKFold(5, shuffle=True, random_state=seed) on train",
            "class_order": C.CLASS_ORDER,
            "sizes": ssp.split.value_counts().reindex(SPLITS).to_dict(),
            "fold_sizes": ssp[ssp.cv_fold >= 0].cv_fold.value_counts().sort_index().to_dict(),
            "feature_sets": {"main": C.FEATURES_MAIN, "ambiguous_sensitivity": C.FEATURES_AMBIGUOUS,
                             "leakage_only": C.FEATURES_LEAKAGE_ONLY},
            "group_unit": "student row (no duplicate feature vectors found)",
        },
        "concrete": {
            "method": "split groups shuffled with RandomState(seed); test then val filled up to "
                      "round(0.2*n) rows, overshooting groups skipped; rest train; "
                      "GroupKFold(5, shuffle=True, random_state=seed) on train by split_group",
            "group_unit": f"split_group = exact 7-component mix groups merged when all components differ "
                          f"<= {C.CONCRETE_NEAR_DUP_TOL} kg/m3",
            "sizes": csp.split.value_counts().reindex(SPLITS).to_dict(),
            "n_split_groups": csp.groupby("split").split_group.nunique().reindex(SPLITS).to_dict(),
            "n_mix_groups": csp.groupby("split").mix_group.nunique().reindex(SPLITS).to_dict(),
            "fold_sizes": csp[csp.cv_fold >= 0].cv_fold.value_counts().sort_index().to_dict(),
            "exact_only_counterfactual": counterfactual,
        },
        "raw_sha256": {k: v["zip_sha256"] for k, v in C.SOURCES.items()},
        "output_sha256": {p.name: sha256_file(p) for p in
                          [OUT / "student_splits.csv", OUT / "concrete_splits.csv"]},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                        "platform": platform.platform()},
    }
    with open(OUT / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=int)

    print(ct.to_string(index=False))
    print(q1b.to_string(index=False))
    print(unseen[unseen.n_unseen_codes > 0].to_string(index=False))
    print(cs.to_string(index=False))
    print(counterfactual)


if __name__ == "__main__":
    main()
