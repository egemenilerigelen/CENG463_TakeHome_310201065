"""Target-conditional diagnostics on the TRAINING split only (validation/test labels unused).

Supports the feature-availability decision for the ambiguous-time columns and
documents the empty 1st-semester records.

Usage: python scripts/student_train_diagnostics.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_student  # noqa: E402

OUT = C.AUDIT_DIR / "student"


def rates(df, col):
    t = pd.crosstab(df[col], df[C.TARGET]).reindex(columns=C.CLASS_ORDER, fill_value=0)
    pct = (100 * t.div(t.sum(axis=1), axis=0)).round(2).add_prefix("pct_")
    out = t.add_prefix("n_").join(pct)
    out.insert(0, "n", t.sum(axis=1))
    out.insert(0, "value", out.index.astype(str))
    out.insert(0, "column", col)
    return out.reset_index(drop=True)


def main():
    df = load_student()
    sp = pd.read_csv(C.SPLIT_DIR / "student_splits.csv")
    tr = df[df.row_id.isin(sp.loc[sp.split == "train", "row_id"])].copy()
    tr["sem1_record_empty"] = (tr["Curricular units 1st sem (enrolled)"].eq(0)
                               & tr["Curricular units 1st sem (credited)"].eq(0)).astype(int)
    tr["course_171"] = tr["Course"].eq(171).astype(int)
    cols = ["Debtor", "Tuition fees up to date", "Scholarship holder", "sem1_record_empty", "course_171"]
    res = pd.concat([rates(tr, c) for c in cols], ignore_index=True)
    sub = tr[tr.course_171 == 1]
    r171 = rates(sub, "sem1_record_empty")
    r171["column"] = "sem1_record_empty | Course==171"
    res = pd.concat([res, r171], ignore_index=True)
    macro = rates(tr.assign(macro=tr["Unemployment rate"].astype(str) + "/" + tr["Inflation rate"].astype(str)
                            + "/" + tr["GDP"].astype(str)), "macro")
    res = pd.concat([res, macro], ignore_index=True)
    res.insert(0, "subset", f"train (n={len(tr)})")
    res.to_csv(OUT / "train_only_target_rates.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
