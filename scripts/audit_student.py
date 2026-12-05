"""Label-free audit of the UCI student dropout dataset (Q1a, Q1e audit table).

Only the overall class counts use the target. Target-conditional diagnostics
are computed on the training split only, in scripts/student_train_diagnostics.py.

Usage: python scripts/audit_student.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import documented_codes, load_student  # noqa: E402

OUT = C.AUDIT_DIR / "student"


def tier_of(col):
    if col in C.TIER_ENROLLMENT:
        return "enrollment", "known at enrollment", "main"
    if col in C.TIER_SEM1:
        return "sem1_end", "end of 1st semester (= prediction time)", "main"
    if col in C.TIER_AMBIGUOUS:
        return "ambiguous", "reference date not documented", "sensitivity_only"
    if col in C.TIER_SEM2:
        return "sem2_end", "end of 2nd semester (after prediction time)", "leakage_demo_only"
    raise KeyError(col)


def vtype_of(col):
    for name, group in [("nominal", C.NOMINAL), ("binary", C.BINARY),
                        ("ordinal", C.ORDINAL), ("numeric", C.NUMERIC)]:
        if col in group:
            return name
    raise KeyError(col)


def evidence_of(col):
    if col in ("Previous qualification (grade)", "Admission grade"):
        return "UCI variables table (0-200 admission-stage grade); absent from paper Table 1"
    if col in C.TIER_AMBIGUOUS[:3]:
        return "Paper Table 1: socioeconomic; status flag from AMS, snapshot date not stated"
    if col in C.TIER_AMBIGUOUS[3:]:
        return "Paper Table 1: macroeconomic (PORDATA, added at merge); reference year not stated"
    groups = {
        "enrollment": "Paper Table 1 (demographic / socioeconomic / academic at enrollment); UCI abstract",
        "sem1_end": "Paper Table 1: academic data at end of 1st semester",
        "sem2_end": "Paper Table 1: academic data at end of 2nd semester",
    }
    return groups[tier_of(col)[0]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_student()
    feats = [c for c in df.columns if c not in ("row_id", C.TARGET)]
    codes = documented_codes()
    n = len(df)

    # ---- class distribution -------------------------------------------------
    vc = df[C.TARGET].value_counts().reindex(C.CLASS_ORDER)
    cls = pd.DataFrame({"class": vc.index, "count": vc.values,
                        "percent": (100 * vc.values / n).round(2)})
    cls.to_csv(OUT / "class_distribution.csv", index=False)
    unexpected_labels = sorted(set(df[C.TARGET]) - set(C.CLASS_ORDER))

    # ---- code audit (nominal + binary) ---------------------------------------
    code_rows = []
    for col in C.NOMINAL + C.BINARY:
        doc = codes.get(col, {})
        counts = df[col].value_counts()
        for code in sorted(set(doc) | set(counts.index)):
            code_rows.append({
                "column": col, "code": int(code), "label": doc.get(code, ""),
                "documented": code in doc, "count": int(counts.get(code, 0)),
                "percent": round(100 * counts.get(code, 0) / n, 3),
            })
    code_df = pd.DataFrame(code_rows)
    code_df.to_csv(OUT / "code_audit.csv", index=False)

    # ---- per-column audit table ---------------------------------------------
    rows = []
    for col in feats:
        s = df[col]
        tier, avail, use = tier_of(col)
        r = {
            "column": col, "variable_type": vtype_of(col), "dtype": str(s.dtype),
            "availability_tier": tier, "available_at": avail, "use_in": use,
            "evidence": evidence_of(col),
            "n_missing": int(s.isna().sum()), "n_unique": int(s.nunique()),
            "min": s.min(), "max": s.max(), "n_zero": int((s == 0).sum()),
        }
        if col in codes:
            cd = code_df[code_df.column == col]
            present = cd[cd["count"] > 0]
            r["n_codes_documented"] = int(cd.documented.sum())
            r["n_codes_present"] = len(present)
            r["n_undocumented_codes_present"] = int((~present.documented).sum())
            r["n_rare_codes_lt10"] = int((present["count"] < 10).sum())
            r["rows_in_rare_codes_lt10"] = int(present.loc[present["count"] < 10, "count"].sum())
            r["top_code_share_pct"] = round(100 * s.value_counts(normalize=True).iloc[0], 2)
        rows.append(r)
    col_df = pd.DataFrame(rows)
    col_df.to_csv(OUT / "column_audit.csv", index=False)

    # ---- duplicates -----------------------------------------------------------
    dup = {
        "full_row_duplicates_incl_target": int(df.drop(columns="row_id").duplicated().sum()),
        "duplicate_feature_vectors_all36": int(df[feats].duplicated().sum()),
        "duplicate_feature_vectors_main_set": int(df[C.FEATURES_MAIN].duplicated().sum()),
        "conflicting_label_groups_main_set": int(
            df.groupby(C.FEATURES_MAIN)[C.TARGET].nunique().gt(1).sum()),
        "rows_in_duplicate_main_vectors": int(df[C.FEATURES_MAIN].duplicated(keep=False).sum()),
    }

    # ---- range / consistency checks (label-free) -----------------------------
    def chk(name, mask, note=""):
        return {"check": name, "n_rows": int(mask.sum()),
                "percent": round(100 * mask.mean(), 3), "note": note}

    checks = []
    checks.append(chk("Application order == 0", df["Application order"] == 0,
                      "UCI text says 0=first choice, but 3026 rows use 1; 0 looks anomalous"))
    checks.append(chk("Application order == 9", df["Application order"] == 9, "single extreme value"))
    checks.append(chk("Previous qualification (grade) outside [0,200]",
                      ~df["Previous qualification (grade)"].between(0, 200)))
    checks.append(chk("Admission grade outside [0,200]", ~df["Admission grade"].between(0, 200)))
    checks.append(chk("Admission grade < 95", df["Admission grade"] < 95,
                      "95 is the usual national minimum; informational"))
    checks.append(chk("Age at enrollment < 17", df["Age at enrollment"] < 17))
    checks.append(chk("Age at enrollment >= 50", df["Age at enrollment"] >= 50, "plausible but rare"))
    checks.append(chk("Nacionality==1 (Portuguese) & International==1",
                      (df["Nacionality"] == 1) & (df["International"] == 1)))
    checks.append(chk("Nacionality!=1 & International==0",
                      (df["Nacionality"] != 1) & (df["International"] == 0)))
    evening_courses = [8014, 9991]
    checks.append(chk("Evening course code (8014/9991) & daytime attendance==1",
                      df["Course"].isin(evening_courses) & (df["Daytime/evening attendance"] == 1)))
    checks.append(chk("Daytime-only course code & evening attendance==0",
                      ~df["Course"].isin(evening_courses) & (df["Daytime/evening attendance"] == 0)))
    for sem in ("1st", "2nd"):
        p = f"Curricular units {sem} sem"
        cr, en, ev, ap, gr, wo = (df[f"{p} ({k})"] for k in
                                  ("credited", "enrolled", "evaluations", "approved", "grade",
                                   "without evaluations"))
        checks += [
            chk(f"{sem}: grade outside [0,20]", ~gr.between(0, 20)),
            chk(f"{sem}: enrolled == 0", en == 0, "no curricular units enrolled"),
            chk(f"{sem}: enrolled == 0 & credited > 0", (en == 0) & (cr > 0),
                "only credited units"),
            chk(f"{sem}: enrolled == 0 & credited == 0", (en == 0) & (cr == 0),
                "empty academic record for the semester"),
            chk(f"{sem}: approved > enrolled", ap > en),
            chk(f"{sem}: without evaluations > enrolled", wo > en),
            chk(f"{sem}: enrolled > 0 & evaluations == 0", (en > 0) & (ev == 0)),
            chk(f"{sem}: approved == 0 & grade > 0", (ap == 0) & (gr > 0)),
            chk(f"{sem}: approved > 0 & grade == 0", (ap > 0) & (gr == 0)),
            chk(f"{sem}: grade == 0 (structural zero: no approved unit)", gr == 0,
                "0 encodes 'no grade', not a real 0/20 average"),
            chk(f"{sem}: 0 < grade < 10 & approved > 0", (gr > 0) & (gr < 10) & (ap > 0),
                "average below pass mark despite approved units"),
        ]
    empty1 = df["Curricular units 1st sem (enrolled)"].eq(0) & df["Curricular units 1st sem (credited)"].eq(0)
    empty2 = df["Curricular units 2nd sem (enrolled)"].eq(0) & df["Curricular units 2nd sem (credited)"].eq(0)
    checks.append(chk("1st & 2nd semester records both empty", empty1 & empty2))
    course_counts = df["Course"].value_counts()
    empty_by_course = df.loc[empty1, "Course"].value_counts()
    for course, k in empty_by_course.items():
        checks.append(chk(f"1st empty record & Course=={course}", empty1 & df["Course"].eq(course),
                          f"{k} of {course_counts[course]} students of this course "
                          f"({100 * k / course_counts[course]:.1f}%)"))
    check_df = pd.DataFrame(checks)
    check_df.to_csv(OUT / "consistency_checks.csv", index=False)

    # ---- macro triples: likely cohort-year proxy -----------------------------
    macro = (df.groupby(["Unemployment rate", "Inflation rate", "GDP"]).size()
             .rename("n_rows").reset_index())
    macro.to_csv(OUT / "macro_triples.csv", index=False)

    # ---- numeric summary ------------------------------------------------------
    num = df[C.NUMERIC + C.ORDINAL].describe(percentiles=[.01, .25, .5, .75, .99]).T
    num.index.name = "column"
    num.round(4).to_csv(OUT / "numeric_summary.csv")

    # ---- compact markdown audit table (Q1e) ----------------------------------
    md = ["| Column | Type | Availability | Use | Unique | Min | Max | Zeros | Missing | Codes (doc/present/undoc/rare<10) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in col_df.itertuples():
        codes_s = ""
        if not pd.isna(getattr(r, "n_codes_documented", np.nan)):
            codes_s = (f"{int(r.n_codes_documented)}/{int(r.n_codes_present)}/"
                       f"{int(r.n_undocumented_codes_present)}/{int(r.n_rare_codes_lt10)}")
        md.append(f"| {r.column} | {r.variable_type} | {r.availability_tier} | {r.use_in} | "
                  f"{r.n_unique} | {r.min:g} | {r.max:g} | {r.n_zero} | {r.n_missing} | {codes_s} |")
    (OUT / "audit_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    summary = {
        "n_rows": n, "n_features": len(feats),
        "class_counts": dict(zip(cls["class"], cls["count"].astype(int))),
        "class_percent": dict(zip(cls["class"], cls["percent"])),
        "unexpected_target_labels": unexpected_labels,
        "total_missing_cells": int(df[feats + [C.TARGET]].isna().sum().sum()),
        "duplicates": dup,
        "undocumented_codes_present": code_df[(~code_df.documented) & (code_df["count"] > 0)]
            [["column", "code", "count"]].to_dict("records"),
        "n_macro_triples": len(macro),
        "feature_sets": {
            "main": len(C.FEATURES_MAIN), "ambiguous_sensitivity": len(C.FEATURES_AMBIGUOUS),
            "leakage_only": len(C.FEATURES_LEAKAGE_ONLY),
        },
        "nonzero_consistency_checks": {r.check: r.n_rows for r in check_df.itertuples() if r.n_rows},
    }
    with open(OUT / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=int)

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED_DIR / "student.csv", index=False)
    print(json.dumps(summary, indent=2, default=int))


if __name__ == "__main__":
    main()
