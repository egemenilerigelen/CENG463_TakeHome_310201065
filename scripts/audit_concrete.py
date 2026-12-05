"""Audit of the UCI Concrete Compressive Strength dataset (Q3a, grouping for splits).

Mix group = identical amounts of the seven components (age ignored).

Usage: python scripts/audit_concrete.py
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import concrete_mix_groups, concrete_split_groups, load_concrete  # noqa: E402

OUT = C.AUDIT_DIR / "concrete"
NEAR_DUP_TOL = C.CONCRETE_NEAR_DUP_TOL


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_concrete()
    df["mix_group"] = concrete_mix_groups(df)
    df["split_group"] = concrete_split_groups(df, df["mix_group"], NEAR_DUP_TOL)
    cols = C.CONCRETE_COLS
    n = len(df)

    # ---- column summary --------------------------------------------------------
    summ = df[cols].describe(percentiles=[.01, .25, .5, .75, .99]).T
    summ.insert(0, "n_missing", df[cols].isna().sum())
    summ.insert(1, "n_zero", (df[cols] == 0).sum())
    summ.insert(2, "n_unique", df[cols].nunique())
    summ.index.name = "column"
    summ["unit"] = ["kg/m3"] * 7 + ["day", "MPa"]
    summ["original_name"] = df.attrs["original_columns"]
    summ.round(4).to_csv(OUT / "column_summary.csv")

    # ---- duplicates ------------------------------------------------------------
    full_dup_mask = df.duplicated(subset=cols, keep=False)
    mixage_mask = df.duplicated(subset=C.CONCRETE_COMPONENTS + ["age_days"], keep=False)
    dup_rows = df[mixage_mask].sort_values(C.CONCRETE_COMPONENTS + ["age_days", "row_id"]).copy()
    dup_rows["exact_full_row_duplicate"] = full_dup_mask[dup_rows.index]
    dup_rows.to_csv(OUT / "duplicate_rows.csv", index=False)
    mixage = df[mixage_mask].groupby(C.CONCRETE_COMPONENTS + ["age_days"])[C.CONCRETE_TARGET]
    rep = mixage.agg(n="size", n_distinct_strength="nunique", strength_min="min",
                     strength_max="max").reset_index()
    rep["strength_range"] = rep.strength_max - rep.strength_min

    # ---- mix groups ------------------------------------------------------------
    g = df.groupby("mix_group")
    groups = pd.DataFrame({
        "n_rows": g.size(),
        "n_distinct_ages": g["age_days"].nunique(),
        "ages": g["age_days"].apply(lambda a: ";".join(map(str, sorted(a.unique())))),
        "n_exact_duplicate_rows": df.groupby("mix_group")[cols].apply(
            lambda x: int(x.duplicated().sum())),
        "split_group": g["split_group"].first(),
        "strength_min": g[C.CONCRETE_TARGET].min().round(2),
        "strength_max": g[C.CONCRETE_TARGET].max().round(2),
        "first_row_id": g["row_id"].min(),
    })
    groups = groups.join(df.groupby("mix_group")[C.CONCRETE_COMPONENTS].first())
    groups.to_csv(OUT / "mix_groups.csv")
    size_dist = (groups.n_rows.value_counts().sort_index().rename("n_groups")
                 .rename_axis("group_size").reset_index())
    size_dist["n_rows"] = size_dist.group_size * size_dist.n_groups
    size_dist["pct_rows"] = (100 * size_dist.n_rows / n).round(2)
    size_dist.to_csv(OUT / "group_size_distribution.csv", index=False)

    age_dist = df.age_days.value_counts().sort_index().rename("n_rows").rename_axis("age_days")
    age_dist.reset_index().to_csv(OUT / "age_distribution.csv", index=False)

    # ---- near-identical mixes (not merged; reported for the leakage check) -----
    comp = groups[C.CONCRETE_COMPONENTS].to_numpy()
    ids = groups.index.to_numpy()
    near = []
    for i, j in combinations(range(len(ids)), 2):
        d = np.abs(comp[i] - comp[j])
        if d.max() <= NEAR_DUP_TOL:
            near.append({"group_a": ids[i], "group_b": ids[j], "max_abs_diff": round(d.max(), 4),
                         "differing_components": ";".join(np.array(C.CONCRETE_COMPONENTS)[d > 0])})
    pd.DataFrame(near, columns=["group_a", "group_b", "max_abs_diff", "differing_components"]) \
        .to_csv(OUT / "near_duplicate_mix_pairs.csv", index=False)

    # ---- split groups (near-duplicate clusters) --------------------------------
    sg = df.groupby("split_group")
    sgroups = pd.DataFrame({"n_rows": sg.size(), "n_mix_groups": sg["mix_group"].nunique(),
                            "mix_groups": sg["mix_group"].apply(lambda m: ";".join(map(str, sorted(m.unique()))))})
    sgroups.to_csv(OUT / "split_groups.csv")
    sg_size = (sgroups.n_rows.value_counts().sort_index().rename("n_groups")
               .rename_axis("group_size").reset_index())
    sg_size.to_csv(OUT / "split_group_size_distribution.csv", index=False)

    # evidence: rows in *different* exact mix groups but the same split group,
    # same age, and strength equal within 0.01 MPa -> duplicate measurements
    ev = []
    for _, part in df.groupby(["split_group", "age_days"]):
        if part["mix_group"].nunique() < 2:
            continue
        r = part.to_dict("records")
        for a, b in combinations(r, 2):
            if a["mix_group"] != b["mix_group"] and abs(a[C.CONCRETE_TARGET] - b[C.CONCRETE_TARGET]) < 0.01:
                ev.append({"row_a": a["row_id"], "row_b": b["row_id"], "mix_group_a": a["mix_group"],
                           "mix_group_b": b["mix_group"], "age_days": a["age_days"],
                           "strength_a": round(a[C.CONCRETE_TARGET], 6),
                           "strength_b": round(b[C.CONCRETE_TARGET], 6)})
    ev_df = pd.DataFrame(ev, columns=["row_a", "row_b", "mix_group_a", "mix_group_b", "age_days",
                                      "strength_a", "strength_b"])
    ev_df.to_csv(OUT / "near_duplicate_same_measurement_pairs.csv", index=False)

    summary = {
        "n_rows": n, "n_columns": len(cols),
        "total_missing_cells": int(df[cols].isna().sum().sum()),
        "zeros_are_absent_components": {c: int((df[c] == 0).sum()) for c in
                                        ["slag", "fly_ash", "superplasticizer"]},
        "exact_full_row_duplicates_extra_copies": int(df.duplicated(subset=cols).sum()),
        "rows_involved_in_exact_duplicates": int(full_dup_mask.sum()),
        "same_mix_same_age_extra_copies": int(df.duplicated(subset=C.CONCRETE_COMPONENTS + ["age_days"]).sum()),
        "same_mix_same_age_cells": len(rep),
        "same_mix_same_age_cells_with_different_strength": int((rep.n_distinct_strength > 1).sum()),
        "max_strength_range_within_mix_age_cell_mpa": round(float(rep.strength_range.max()), 3),
        "n_mix_groups": int(groups.shape[0]),
        "group_size": {"min": int(groups.n_rows.min()), "median": float(groups.n_rows.median()),
                       "mean": round(float(groups.n_rows.mean()), 3), "max": int(groups.n_rows.max())},
        "singleton_groups": int((groups.n_rows == 1).sum()),
        "rows_in_groups_ge_5": int(groups.n_rows[groups.n_rows >= 5].sum()),
        "n_distinct_ages": int(df.age_days.nunique()),
        "near_duplicate_tolerance_kg_m3": NEAR_DUP_TOL,
        "n_near_duplicate_mix_pairs": len(near),
        "n_split_groups": int(sgroups.shape[0]),
        "split_groups_merging_multiple_mixes": int((sgroups.n_mix_groups > 1).sum()),
        "split_group_size": {"min": int(sgroups.n_rows.min()), "median": float(sgroups.n_rows.median()),
                             "max": int(sgroups.n_rows.max())},
        "cross_mix_pairs_same_age_strength_within_0.01mpa": len(ev_df),
    }
    with open(OUT / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=int)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED_DIR / "concrete.csv", index=False)
    print(json.dumps(summary, indent=2, default=int))
    print(size_dist.to_string(index=False))
    print(sg_size.to_string(index=False))


if __name__ == "__main__":
    main()
