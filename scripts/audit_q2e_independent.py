"""Independent self-audit of Q2(e) (does not import ceng463 or the Q2 scripts for the analysis).

Rebuilds the frozen LR (C=0.1, balanced) from the raw UCI zip and the saved split
file with its own preprocessing code, then recomputes the Q2(e) quantities and
compares them with outputs/q2c and outputs/q2e. Final-test rows are dropped
before any feature is touched. Also probes two interpretation choices:
  * contribution baseline: z = 0 (used in Q2(e)) vs. the train mean of every
    transformed column (an "average training student")
  * distributional robustness of the median-based hypothesis statements
Finally, matches the train rows with Curricular units 1st sem (enrolled) == 0
to the selected LR's (C=0.1, balanced) saved Q2(b) out-of-fold predictions by
row_id, checks label and fold membership, and writes the true x predicted counts.
That part uses only train rows and the saved OOF file (no refit).

Usage: python scripts/audit_q2e_independent.py [--out-dir DIR]   (default: outputs/q2e)
Exit status 1 if any comparison fails.
"""
import argparse
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Dropout", "Enrolled", "Graduate"]
# independent copy of the documented 24-input design (docs/Q1.md); compared with config below
ENROLL = ["Marital status", "Application mode", "Application order", "Course", "Daytime/evening attendance",
          "Previous qualification", "Previous qualification (grade)", "Nacionality", "Mother's qualification",
          "Father's qualification", "Mother's occupation", "Father's occupation", "Admission grade", "Displaced",
          "Educational special needs", "Gender", "Age at enrollment", "International"]
SEM1 = [f"Curricular units 1st sem ({x})" for x in
        ("credited", "enrolled", "evaluations", "approved", "grade", "without evaluations")]
NOMINAL = ["Marital status", "Application mode", "Course", "Previous qualification", "Nacionality",
           "Mother's qualification", "Father's qualification", "Mother's occupation", "Father's occupation"]
BINARY = ["Daytime/evening attendance", "Displaced", "Educational special needs", "Gender", "International"]
NUMERIC = ["Previous qualification (grade)", "Admission grade", "Age at enrollment", "Application order"] + SEM1

results = []


def check(name, ok, detail=""):
    results.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/q2e", help="output directory (default: outputs/q2e)")
    out_dir = ap.parse_args().out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "data/raw/uci697_student_dropout.zip") as zf:
        raw = pd.read_csv(io.BytesIO(zf.read("data.csv")), sep=";", encoding="utf-8-sig")
    raw.columns = [c.strip() for c in raw.columns]
    raw.insert(0, "row_id", range(len(raw)))
    sp = pd.read_csv(ROOT / "outputs/splits/student_splits.csv")
    df = raw.merge(sp[["row_id", "split"]], on="row_id", validate="one_to_one")
    df = df[df.split != "test"]                                # test dropped before anything else
    check("independent loader: 2,654 train + 885 validation rows, no test row",
          (df.split == "train").sum() == 2654 and (df.split == "val").sum() == 885 and "test" not in set(df.split))

    sys.path.insert(0, str(ROOT))
    from ceng463 import config as C                             # cross-check only
    feats = ENROLL + SEM1
    check("independent 24-input list == config.FEATURES_MAIN (as a set)",
          set(feats) == set(C.FEATURES_MAIN) and len(feats) == 24
          and set(NOMINAL + BINARY + NUMERIC) == set(feats))

    order_num = [f for f in C.FEATURES_MAIN if f in NUMERIC]    # same column order as the project
    order_nom = [f for f in C.FEATURES_MAIN if f in NOMINAL]
    order_bin = [f for f in C.FEATURES_MAIN if f in BINARY]
    prep = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), order_num),
        ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), order_nom),
        ("bin", SimpleImputer(strategy="most_frequent"), order_bin)])
    clf = LogisticRegression(C=0.1, class_weight="balanced", solver="lbfgs", max_iter=2000, random_state=463)
    tr, va = df[df.split == "train"], df[df.split == "val"].sort_values("row_id")
    Ztr = prep.fit_transform(tr[feats])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        clf.fit(Ztr, tr["Target"])
    Zva = prep.transform(va[feats])
    L = np.einsum("ij,kj->ik", Zva, clf.coef_) + clf.intercept_
    E = np.exp(L - L.max(1, keepdims=True))
    P = E / E.sum(1, keepdims=True)
    pred = np.array(CLASSES)[L.argmax(1)]

    q2c = pd.read_csv(ROOT / "outputs/q2c/q2c_predictions_logreg.csv").sort_values("row_id")
    check("independent pipeline reproduces Q2(c) validation predictions",
          np.array_equal(q2c.row_id.to_numpy(), va.row_id.to_numpy()) and np.array_equal(pred, q2c.y_pred.to_numpy()),
          f"mismatches={(pred != q2c.y_pred.to_numpy()).sum()}")
    dp = np.abs(P - q2c[[f"p_{c}" for c in CLASSES]].to_numpy()).max()
    check("independent probabilities match Q2(c) (|dp| < 1e-9)", dp < 1e-9, f"max |dp|={dp:.1e}")

    # ---- errors, pairs, selection -------------------------------------------------------
    ci = {c: i for i, c in enumerate(CLASSES)}
    v = va[["row_id"] + feats].copy()
    v["y_true"], v["y_pred"] = va["Target"].to_numpy(), pred
    v["p_true"] = P[np.arange(len(v)), v.y_true.map(ci)]
    v["p_pred"] = P[np.arange(len(v)), v.y_pred.map(ci)]
    v["margin"] = v.p_pred - v.p_true
    err = v[v.y_true != v.y_pred]
    pairs = [(t, p) for t in CLASSES for p in CLASSES if t != p]
    counts = [int(((err.y_true == t) & (err.y_pred == p)).sum()) for t, p in pairs]
    check("284 errors; pair counts 68/39/28/43/39/67", len(err) == 284 and counts == [68, 39, 28, 43, 39, 67], counts)
    picks = []
    for t, p in pairs:
        g = err[(err.y_true == t) & (err.y_pred == p)]
        picks.append(int(g.loc[g.margin == g.margin.min(), "row_id"].min()))
        picks.append(int(g.loc[g.margin == g.margin.max(), "row_id"].min()))
    sel = pd.read_csv(ROOT / "outputs/q2e/q2e_selected_examples.csv")
    check("independent selection == the 12 saved examples (same order)", picks == sel.row_id.tolist(), picks)
    mins = err.groupby(["y_true", "y_pred"]).margin.min()
    check("smallest selected margin is strictly positive (no exact probability tie decided by class order)",
          (mins > 0).all(), f"min margin={mins.min():.2e}")
    second = {}
    for t, p in pairs:
        g = err[(err.y_true == t) & (err.y_pred == p)].margin.sort_values()
        second[f"{t[0]}->{p[0]}"] = (round(float(g.iloc[1] - g.iloc[0]), 5), round(float(g.iloc[-1] - g.iloc[-2]), 5))
    print("gap to next candidate (borderline, confident):", second)

    # ---- contributions: z=0 baseline (as saved) vs train-mean baseline ---------------------
    names = []
    for name, tf, cols in prep.transformers_:
        if name == "nom":
            for c, cats in zip(cols, tf.named_steps["oh"].categories_):
                names += [c] * len(cats)
        elif name != "remainder":
            names += list(cols)
    names = np.array(names)
    zbar = Ztr.mean(0)
    pos = {r: i for i, r in enumerate(va.row_id)}
    saved_top = sel.set_index("row_id")[["top1_field_zero_baseline", "top2_field_zero_baseline",
                                         "top3_field_zero_baseline"]]
    saved_top_mean = sel.set_index("row_id")[["top1_field", "top2_field", "top3_field"]]
    same_zero, same_mean, rows = True, True, []
    for rid in picks:
        i = pos[rid]
        t, p = v.iloc[i].y_true, v.iloc[i].y_pred
        w = clf.coef_[ci[p]] - clf.coef_[ci[t]]
        c0 = pd.Series(w * Zva[i]).groupby(names).sum().sort_values(ascending=False)
        cm = pd.Series(w * (Zva[i] - zbar)).groupby(names).sum().sort_values(ascending=False)
        same_zero &= list(c0.index[:3]) == saved_top.loc[rid].tolist()
        same_mean &= list(cm.index[:3]) == saved_top_mean.loc[rid].tolist()
        rows.append({"row_id": rid, "pair": f"{t}->{p}", "top3_zero_baseline": ", ".join(c0.index[:3]),
                     "top3_mean_baseline": ", ".join(cm.index[:3]),
                     "n_top3_shared": len(set(c0.index[:3]) & set(cm.index[:3])),
                     "mean_baseline_top1_value": round(float(cm.iloc[0]), 3)})
    check("independent top-3 fields == saved Q2(e) top-3 for both baselines (train mean, zero)",
          same_zero and same_mean)
    base = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 120)
    print("\n", base.to_string(index=False))
    base.to_csv(out_dir / "q2e_audit_contribution_baselines.csv", index=False)

    # ---- distribution checks behind the hypothesis statements -------------------------------
    v["ratio"] = np.where(v[SEM1[1]] > 0, v[SEM1[3]] / v[SEM1[1]].where(v[SEM1[1]] > 0), np.nan)
    def cell(t, p):
        return v[(v.y_true == t) & (v.y_pred == p)]
    out = []
    for t, p in [(a, b) for a in CLASSES for b in CLASSES]:
        g = cell(t, p)
        out.append({"cell": f"{t[0]}->{p[0]}", "n": len(g),
                    "ratio>=0.8": round(float((g.ratio >= 0.8).mean()), 3),
                    "approved q1/q2/q3": "/".join(f"{x:g}" for x in g[SEM1[3]].quantile([.25, .5, .75])),
                    "grade q1/q2/q3": "/".join(f"{x:.1f}" for x in g[SEM1[4]].quantile([.25, .5, .75])),
                    "evaluations mean (q1/q2/q3)": f"{g[SEM1[2]].mean():.1f} ("
                    + "/".join(f"{x:g}" for x in g[SEM1[2]].quantile([.25, .5, .75])) + ")",
                    "enrolled==0": int((g[SEM1[1]] == 0).sum())})
    dist = pd.DataFrame(out)
    print("\n", dist.to_string(index=False))
    dist.to_csv(out_dir / "q2e_audit_distributions.csv", index=False)
    grad0 = v[(v.y_true == "Graduate") & (v[SEM1[1]] == 0)]
    print("validation Graduates with enrolled==0:", len(grad0), "predicted:", grad0.y_pred.value_counts().to_dict())
    allz = v[v[SEM1[1]] == 0]
    print("all validation enrolled==0 by true class:", allz.y_true.value_counts().to_dict(),
          "| credited median:", allz[SEM1[0]].median())

    # ---- numbers quoted in docs/Q2.md (Claude görev 9) ---------------------------------------
    cp = pd.read_csv(ROOT / "outputs/q2e/q2e_cell_profiles.csv").set_index(["true", "pred"])
    dg, gd, ed = cell("Dropout", "Graduate"), cell("Graduate", "Dropout"), cell("Enrolled", "Dropout")
    claims = {
        "D->G median approved 6, grade 13.2 (13.167)": dg[SEM1[3]].median() == 6 and round(dg[SEM1[4]].median(), 1) == 13.2,
        "D->G 34/39 ratio >= 0.8": int((dg.ratio >= 0.8).sum()) == 34 and len(dg) == 39,
        "D->D zero-approved 63.3%": round(float((cell("Dropout", "Dropout")[SEM1[3]] == 0).mean()), 3) == 0.633,
        "E->D median approved 2.5, zero-approved 35.7%": ed[SEM1[3]].median() == 2.5
        and round(float((ed[SEM1[3]] == 0).mean()), 3) == 0.357,
        "G->D enrolled==0: 12 (30.8%)": int((gd[SEM1[1]] == 0).sum()) == 12 and round(12 / len(gd), 3) == 0.308,
        "eval medians: D->E 10, E->E 11, G->E 10; D->D 6, G->G 7": [cell(*c)[SEM1[2]].median() for c in
            [("Dropout", "Enrolled"), ("Enrolled", "Enrolled"), ("Graduate", "Enrolled"), ("Dropout", "Dropout"),
             ("Graduate", "Graduate")]] == [10, 11, 10, 6, 7],
        "saved cell profiles n == independent counts": all(cp.loc[(t, p), "n"] == len(cell(t, p))
                                                           for t in CLASSES for p in CLASSES),
    }
    for k, ok in claims.items():
        check(f"doc claim: {k}", ok)

    # ---- train enrolled == 0 subgroup vs. the selected LR's saved Q2(b) OOF predictions ---------
    cid = "lr_C0.1_cwbalanced"
    selq = pd.read_csv(ROOT / "outputs/q2b/q2b_selected.csv").query("family == 'logreg'")
    check("Q2(b) selected logreg candidate is lr_C0.1_cwbalanced (C=0.1, balanced)",
          len(selq) == 1 and selq.candidate_id.iloc[0] == cid and selq.C.iloc[0] == 0.1
          and selq.class_weight.iloc[0] == "balanced" and bool(selq.selected.iloc[0]))
    oof = pd.read_csv(ROOT / "outputs/q2b/q2b_oof_predictions.csv", usecols=["row_id", "fold", "y_true", cid])
    trf = tr[["row_id", "Target", SEM1[1]]].merge(sp[["row_id", "cv_fold"]], on="row_id", validate="one_to_one")
    check("saved OOF rows == independently loaded train rows (2,654 unique row_ids)",
          len(oof) == 2654 and oof.row_id.is_unique and set(oof.row_id) == set(trf.row_id))
    z = trf[trf[SEM1[1]] == 0].merge(oof, on="row_id", how="left", validate="one_to_one")
    check("enrolled==0 train rows: OOF prediction present, raw Target == OOF y_true, split cv_fold == OOF fold (0-4)",
          len(z) > 0 and z[cid].notna().all() and (z.Target == z.y_true).all() and (z.cv_fold == z.fold).all()
          and z.fold.isin(range(5)).all() and z[cid].isin(CLASSES).all(), f"n={len(z)}")
    ct = pd.crosstab(z.Target, z[cid]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    ct_out = pd.DataFrame({"scope": "train_oof_q2b", "subgroup": f"{SEM1[1]} == 0", "candidate_id": cid,
                           "true_class": CLASSES,
                           **{f"pred_{c}": ct[c].to_numpy() for c in CLASSES},
                           "row_total": ct.sum(1).to_numpy()})
    print(f"\ntrain enrolled==0 (n={len(z)}) true x predicted, {cid} OOF:\n", ct_out.to_string(index=False))
    ct_out.to_csv(out_dir / "q2e_audit_train_enrolled0_oof_crosstab.csv", index=False)

    n_fail = sum(not r["pass"] for r in results)
    pd.DataFrame(results).to_csv(out_dir / "q2e_audit_checks.csv", index=False)
    print(f"\n{len(results) - n_fail}/{len(results)} audit checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
