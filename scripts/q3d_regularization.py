"""Q3(d) Ridge and Lasso regularisation strength by group CV, and coefficient comparison.

Grids (fixed in docs/Q3.md):
    Ridge  alpha in np.logspace(-4, 4, 17)
    Lasso  alpha in np.logspace(-4, 2, 13), max_iter=100000, tol=1e-5
Each (candidate, fold) fits a fresh Pipeline(make_concrete_scaler(), model) on the
fold's fit rows (618 train rows, 8 inputs, 5 saved group folds, target MPa).
Selection per family: lowest unweighted mean CV RMSE over the 5 folds; on an exact
tie the larger alpha. Ridge alpha=1 and Lasso alpha=0.1 must reproduce Q3(b).

Then OLS and the selected Ridge / Lasso are fit on all 618 train rows with the same
scaler, and their coefficients are compared on the standardised input scale
(per-feature coefficients, L2 / L1 norms, zero counts).

Warnings: ConvergenceWarning, fit RuntimeWarning and predict RuntimeWarning are
counted separately. Every linear prediction is recomputed BLAS-free with einsum,
and every Ridge solution is checked against an independent normal-equation solve.
The separate validation and test partitions are not used.

Usage: python scripts/q3d_regularization.py [--out-dir DIR]   (default: outputs/q3d)
Exit status 1 if any check fails.
"""
import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import concrete_train_folds, load_concrete, load_concrete_membership, sha256_file  # noqa: E402
from ceng463.preprocess import make_concrete_scaler  # noqa: E402

FEATS = list(C.CONCRETE_FEATURES)
TARGET = C.CONCRETE_TARGET
ID_COLS = ["row_id", "mix_group", "split_group", "cv_fold"]      # passed in to prove the scaler drops them
LASSO_MAX_ITER, LASSO_TOL = 100000, 1e-5
GRIDS = {"ridge": np.logspace(-4, 4, 17), "lasso": np.logspace(-4, 2, 13)}
Q3B = C.OUT_DIR / "q3b"
Q3B_REF = {"ridge": (1.0, "ridge_a1"), "lasso": (0.1, "lasso_a0.1")}
PAIR = ("water", "superplasticizer")
METRICS = ("mae", "rmse", "r2")


def make_model(family, alpha=None):
    if family == "ols":
        m = LinearRegression()
    elif family == "ridge":
        m = Ridge(alpha=alpha)
    else:
        m = Lasso(alpha=alpha, max_iter=LASSO_MAX_ITER, tol=LASSO_TOL)
    return Pipeline([("scale", make_concrete_scaler()), ("model", m)])


def cid(family, alpha):
    return f"{family}_a{alpha:g}"


def fit_predict(pipe, X_fit, y_fit, X_eval):
    """Fit and predict with warnings counted separately; returns (pred, info)."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", RuntimeWarning)
        pipe.fit(X_fit, y_fit)
    conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    fit_rt = sum(issubclass(x.category, RuntimeWarning) for x in w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        p = pipe.predict(X_eval)
    pred_rt = sum(issubclass(x.category, RuntimeWarning) for x in w)
    model = pipe.named_steps["model"]
    Z = pipe.named_steps["scale"].transform(X_eval)
    p_einsum = np.einsum("ij,j->i", Z, model.coef_) + model.intercept_
    return p, {"convergence_warnings": conv, "fit_runtime_warnings": fit_rt, "predict_runtime_warnings": pred_rt,
               "predictions_finite": bool(np.isfinite(p).all()),
               "max_abs_diff_vs_einsum_prediction": float(np.abs(p - p_einsum).max())}


def ridge_normal_equations(pipe, X_fit, y_fit, alpha):
    """Independent Ridge solution: (Zc'Zc + alpha I) w = Zc'yc on the pipeline's standardised fit rows (einsum, LAPACK solve)."""
    Z = pipe.named_steps["scale"].transform(X_fit)
    y = np.asarray(y_fit, dtype=float)
    zm, ym = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zm, y - ym
    w = np.linalg.solve(np.einsum("ni,nj->ij", Zc, Zc) + alpha * np.eye(Z.shape[1]), np.einsum("ni,n->i", Zc, yc))
    b = ym - np.einsum("i,i->", zm, w)
    model = pipe.named_steps["model"]
    return float(np.abs(model.coef_ - w).max()), float(abs(model.intercept_ - b))


checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q3d", help="output directory (default: outputs/q3d)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    raw = load_concrete()
    mem = load_concrete_membership()
    train_ids = mem.loc[mem.split == "train", "row_id"].sort_values().to_numpy()
    tr = (raw.set_index("row_id").loc[train_ids, FEATS + [TARGET]]
          .join(mem.set_index("row_id")[["mix_group", "split_group", "cv_fold"]]))
    tr.insert(0, "row_id", tr.index)
    cols = FEATS + ID_COLS
    check("analysis frame = 618 train rows, finite inputs and target",
          len(tr) == 618 and np.isfinite(tr[FEATS + [TARGET]].to_numpy(dtype=float)).all())
    check("grids: Ridge 17 values 1e-4..1e4 incl. exactly 1.0; Lasso 13 values 1e-4..1e2 incl. exactly 0.1",
          len(GRIDS["ridge"]) == 17 and len(GRIDS["lasso"]) == 13 and 1.0 in GRIDS["ridge"] and 0.1 in GRIDS["lasso"]
          and np.isclose(GRIDS["ridge"][[0, -1]], [1e-4, 1e4]).all() and np.isclose(GRIDS["lasso"][[0, -1]], [1e-4, 1e2]).all())

    # ---- CV grid -----------------------------------------------------------------------------------
    folds = list(concrete_train_folds(mem))
    fold_rows, preds = [], []
    for fam, grid in GRIDS.items():
        for gi, a in enumerate(grid):
            for k, fit_ids, cv_ids in folds:
                fit, cv = tr.loc[fit_ids], tr.loc[cv_ids]
                pipe = make_model(fam, a)
                p, info = fit_predict(pipe, fit[cols], fit[TARGET], cv[cols])
                model, ct = pipe.named_steps["model"], pipe.named_steps["scale"]
                ss = ct.named_transformers_["scale"]
                y = cv[TARGET].to_numpy()
                rec = {"family": fam, "candidate_id": cid(fam, a), "alpha": a, "grid_order": gi, "fold": k,
                       "n_fit": len(fit_ids), "n_cv_val": len(cv_ids),
                       "mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))),
                       "r2": r2_score(y, p),
                       "coef_l2": float(np.sqrt((model.coef_ ** 2).sum())), "n_zero_coef": int((model.coef_ == 0).sum()),
                       "split_group_intersection": len(set(fit.split_group) & set(cv.split_group)),
                       "row_intersection": len(set(fit_ids) & set(cv_ids)),
                       "rows_all_train": bool(set(fit_ids) <= set(train_ids) and set(cv_ids) <= set(train_ids)),
                       "inputs_ok": list(ss.feature_names_in_) == FEATS and list(ct.get_feature_names_out()) == FEATS,
                       "scaler_fit_rows_ok": bool(np.all(ss.n_samples_seen_ == len(fit_ids)))
                       and np.allclose(ss.mean_, fit[FEATS].mean().to_numpy(), rtol=0, atol=1e-9),
                       **info}
                if fam == "lasso":
                    rec.update({"lasso_n_iter": int(model.n_iter_), "lasso_dual_gap": float(model.dual_gap_)})
                else:
                    dc, di = ridge_normal_equations(pipe, fit[cols], fit[TARGET], a)
                    rec.update({"ridge_max_abs_coef_diff_vs_normal_eq": dc, "ridge_abs_intercept_diff_vs_normal_eq": di})
                fold_rows.append(rec)
                preds.append(pd.DataFrame({"family": fam, "candidate_id": cid(fam, a), "alpha": a, "row_id": cv_ids,
                                           "cv_fold": cv.cv_fold.to_numpy(), "split_group": cv.split_group.to_numpy(),
                                           "y_true_mpa": y, "y_pred_mpa": p}))
    fm = pd.DataFrame(fold_rows)
    oof = pd.concat(preds, ignore_index=True)

    n_cand = sum(len(g) for g in GRIDS.values())
    check(f"{n_cand} candidates x 5 folds fitted; fit + CV-validation = 618; fold sizes 129/124/115/115/135",
          len(fm) == 5 * n_cand and ((fm.n_fit + fm.n_cv_val) == 618).all()
          and fm.groupby("fold").n_cv_val.first().tolist() == [129, 124, 115, 115, 135])
    check("every fit: split_group and row intersection fit vs CV-validation = 0, rows from train only",
          (fm.split_group_intersection == 0).all() and (fm.row_intersection == 0).all() and fm.rows_all_train.all())
    check("every fit: scaler learned from that fold's fit rows; model sees exactly the 8 inputs",
          fm.inputs_ok.all() and fm.scaler_fit_rows_ok.all())
    la = fm[fm.family == "lasso"]
    check("Lasso converged in every fit (no ConvergenceWarning, n_iter_ < max_iter)",
          (la.convergence_warnings == 0).all() and (la.lasso_n_iter < LASSO_MAX_ITER).all(),
          f"max n_iter={la.lasso_n_iter.max()}")
    check("all CV predictions finite and == einsum recomputation (|diff| <= 1e-9)",
          fm.predictions_finite.all() and (fm.max_abs_diff_vs_einsum_prediction <= 1e-9).all(),
          f"max |diff|={fm.max_abs_diff_vs_einsum_prediction.max():.1e}")
    ri = fm[fm.family == "ridge"]
    check("Ridge coefficients and intercept == independent normal-equation solve (<= 1e-9)",
          (ri.ridge_max_abs_coef_diff_vs_normal_eq <= 1e-9).all() and (ri.ridge_abs_intercept_diff_vs_normal_eq <= 1e-9).all(),
          f"max coef diff={ri.ridge_max_abs_coef_diff_vs_normal_eq.max():.1e}, "
          f"max intercept diff={ri.ridge_abs_intercept_diff_vs_normal_eq.max():.1e}")

    # ---- OOF: write, read back, verify ------------------------------------------------------------
    oof.to_csv(out / "q3d_oof_predictions.csv", index=False)
    saved = pd.read_csv(out / "q3d_oof_predictions.csv", float_precision="round_trip")
    memi = mem.set_index("row_id")
    cov = all(len(s) == 618 and s.row_id.is_unique and set(s.row_id) == set(train_ids)
              and (s.cv_fold.to_numpy() == memi.loc[s.row_id, "cv_fold"].to_numpy()).all()
              and (s.split_group.to_numpy() == memi.loc[s.row_id, "split_group"].to_numpy()).all()
              and np.array_equal(s.y_true_mpa.to_numpy(), tr.loc[s.row_id, TARGET].to_numpy())
              for _, s in saved.groupby("candidate_id"))
    check("OOF coverage 618/618 for every candidate; cv_fold, split_group, true MPa match membership/raw",
          cov and saved.candidate_id.nunique() == n_cand)
    check("saved OOF predictions round-trip exactly",
          np.array_equal(saved.y_pred_mpa.to_numpy(), oof.y_pred_mpa.to_numpy()) and np.array_equal(saved.alpha, oof.alpha))
    rows = []
    for (c, k), s in saved.groupby(["candidate_id", "cv_fold"]):
        e, yt = s.y_true_mpa.to_numpy() - s.y_pred_mpa.to_numpy(), s.y_true_mpa.to_numpy()
        rows.append({"candidate_id": c, "fold": k, "mae_re": np.abs(e).mean(), "rmse_re": np.sqrt((e ** 2).mean()),
                     "r2_re": 1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum()})
    rc = fm.merge(pd.DataFrame(rows), on=["candidate_id", "fold"], validate="one_to_one")
    md = max(float((rc[m] - rc[f"{m}_re"]).abs().max()) for m in METRICS)
    check("fold MAE / RMSE / R^2 recomputed from the saved OOF file == fold table", md <= 1e-9, f"max |diff|={md:.1e}")

    # ---- Q3(b) reference -----------------------------------------------------------------------
    qb = pd.read_csv(Q3B / "q3b_oof_predictions.csv", float_precision="round_trip")
    qbf = pd.read_csv(Q3B / "q3b_fold_metrics.csv", float_precision="round_trip")
    ref_rows = []
    for fam, (a, name) in Q3B_REF.items():
        b = qb[qb.model == name].set_index("row_id").sort_index()
        s = saved[saved.candidate_id == cid(fam, a)].set_index("row_id").loc[b.index]
        f_new = fm[fm.candidate_id == cid(fam, a)].set_index("fold")
        f_old = qbf[qbf.model == name].set_index("fold").loc[f_new.index]
        ref_rows.append({"family": fam, "alpha": a, "q3b_model": name, "n_rows": len(b),
                         "max_abs_oof_diff": float(np.abs(s.y_pred_mpa - b.y_pred_mpa).max()),
                         **{f"max_abs_fold_{m}_diff": float((f_new[m] - f_old[m]).abs().max()) for m in METRICS}})
    ref = pd.DataFrame(ref_rows)
    check("Ridge alpha=1 and Lasso alpha=0.1 reproduce Q3(b) OOF predictions and fold MAE/RMSE/R^2",
          (ref.n_rows == 618).all() and (ref.drop(columns=["family", "alpha", "q3b_model", "n_rows"]) <= 1e-12).all().all(),
          f"max |diff|={ref.drop(columns=['family', 'alpha', 'q3b_model', 'n_rows']).to_numpy().max():.1e}")

    # ---- summary and selection ------------------------------------------------------------------
    srows = []
    for (fam, c), f in fm.groupby(["family", "candidate_id"], sort=False):
        r = {"family": fam, "candidate_id": c, "alpha": f.alpha.iloc[0], "grid_order": int(f.grid_order.iloc[0]),
             "n_folds": len(f)}
        for m in METRICS:
            r[f"{m}_mean"], r[f"{m}_sd_sample"] = f[m].mean(), f[m].std(ddof=1)
        r.update({"rmse_min": f.rmse.min(), "rmse_max": f.rmse.max(), "coef_l2_mean": f.coef_l2.mean(),
                  "n_zero_coef_mean": f.n_zero_coef.mean(), "n_zero_coef_min": f.n_zero_coef.min(),
                  "n_zero_coef_max": f.n_zero_coef.max(),
                  "fit_runtime_warnings": int(f.fit_runtime_warnings.sum()),
                  "predict_runtime_warnings": int(f.predict_runtime_warnings.sum())})
        if fam == "lasso":
            r["lasso_n_iter_max"] = int(f.lasso_n_iter.max())
        srows.append(r)
    sm = pd.DataFrame(srows)
    re_s = rc.groupby("candidate_id").rmse_re.agg(["mean", lambda x: x.std(ddof=1)])
    re_s.columns = ["m", "s"]
    smi = sm.set_index("candidate_id")
    check("summary mean and sample SD of RMSE recomputed from the saved OOF file",
          np.allclose(smi.loc[re_s.index, "rmse_mean"], re_s.m, rtol=0, atol=1e-9)
          and np.allclose(smi.loc[re_s.index, "rmse_sd_sample"], re_s.s, rtol=0, atol=1e-9))
    sm["rank_rmse_mean_in_family"] = sm.groupby("family").rmse_mean.rank(method="min").astype(int)
    sm["selected"] = False
    ols_ref = pd.read_csv(Q3B / "q3b_summary.csv", float_precision="round_trip").set_index("model").loc["ols"]
    selection = {"rule": "per family: lowest unweighted mean CV RMSE over the 5 saved folds; exact tie -> larger alpha",
                 "uses": "train CV only; separate validation and test partitions not used",
                 "q3b_ols_reference_rmse_mean": ols_ref.rmse_mean, "q3b_ols_reference_rmse_sd_sample": ols_ref.rmse_sd_sample}
    for fam, grid in GRIDS.items():
        f = sm[sm.family == fam]
        best = f.rmse_mean.min()
        tied = f[f.rmse_mean == best].sort_values("alpha", ascending=False)
        s = tied.iloc[0]
        sm.loc[sm.candidate_id == s.candidate_id, "selected"] = True
        ru = f[f.candidate_id != s.candidate_id].sort_values(["rmse_mean", "alpha"], ascending=[True, False]).iloc[0]
        q3b_fixed = f[f.alpha == Q3B_REF[fam][0]].iloc[0]
        selection[fam] = {"selected_alpha": s.alpha, "candidate_id": s.candidate_id, "rmse_mean": s.rmse_mean,
                          "rmse_sd_sample": s.rmse_sd_sample, "mae_mean": s.mae_mean, "r2_mean": s.r2_mean,
                          "n_candidates_at_minimum": int(len(tied)),
                          "at_grid_edge": bool(s.alpha in (grid.min(), grid.max())),
                          "runner_up_alpha": ru.alpha, "runner_up_rmse_mean": ru.rmse_mean,
                          "margin_to_runner_up": ru.rmse_mean - s.rmse_mean,
                          "q3b_fixed_alpha": Q3B_REF[fam][0], "q3b_fixed_rmse_mean": q3b_fixed.rmse_mean,
                          "improvement_vs_q3b_fixed": q3b_fixed.rmse_mean - s.rmse_mean,
                          "difference_vs_q3b_ols": ols_ref.rmse_mean - s.rmse_mean}
    check("exactly one selected alpha per family", sm.groupby("family").selected.sum().to_dict() == {"lasso": 1, "ridge": 1},
          {f: selection[f]["selected_alpha"] for f in GRIDS})

    # ---- full-train fit: OLS + selected Ridge / Lasso, standardised coefficients ------------------------
    full = {"ols": make_model("ols"), "ridge": make_model("ridge", selection["ridge"]["selected_alpha"]),
            "lasso": make_model("lasso", selection["lasso"]["selected_alpha"])}
    finfo, scalers, train_rmse = {}, {}, {}
    for name, pipe in full.items():
        pred, info = fit_predict(pipe, tr[cols], tr[TARGET], tr[cols])
        finfo[name] = info
        train_rmse[name] = float(np.sqrt(mean_squared_error(tr[TARGET], pred)))
        ss = pipe.named_steps["scale"].named_transformers_["scale"]
        scalers[name] = (ss.mean_, ss.scale_, int(np.max(ss.n_samples_seen_)))
    check("full-train fits: identical scaler (618 rows) for OLS, Ridge and Lasso",
          all(scalers[n][2] == 618 and np.array_equal(scalers[n][0], scalers["ols"][0])
              and np.array_equal(scalers[n][1], scalers["ols"][1]) for n in full))
    check("full-train fits: predictions finite and == einsum; Lasso converged",
          all(finfo[n]["predictions_finite"] and finfo[n]["max_abs_diff_vs_einsum_prediction"] <= 1e-9 for n in full)
          and finfo["lasso"]["convergence_warnings"] == 0
          and full["lasso"].named_steps["model"].n_iter_ < LASSO_MAX_ITER)
    dc, di = ridge_normal_equations(full["ridge"], tr[cols], tr[TARGET], selection["ridge"]["selected_alpha"])
    check("full-train Ridge == independent normal-equation solve", dc <= 1e-9 and di <= 1e-9,
          f"coef diff={dc:.1e}, intercept diff={di:.1e}")
    coef = pd.DataFrame({"field": FEATS, "scaler_mean": scalers["ols"][0], "scaler_scale_sd": scalers["ols"][1]})
    for n in full:
        coef[f"coef_{n}"] = full[n].named_steps["model"].coef_
    coef["ridge_minus_ols"] = coef.coef_ridge - coef.coef_ols
    coef["lasso_minus_ols"] = coef.coef_lasso - coef.coef_ols
    coef["ridge_over_ols"] = coef.coef_ridge / coef.coef_ols
    coef["lasso_over_ols"] = coef.coef_lasso / coef.coef_ols
    coef["lasso_is_zero"] = coef.coef_lasso == 0
    coef["in_q3a_strongest_pair"] = coef.field.isin(PAIR)
    predictor_correlation = tr[FEATS].corr().to_numpy()
    coef["train_vif"] = np.diag(np.linalg.solve(predictor_correlation, np.eye(len(FEATS))))
    norms = pd.DataFrame([{"model": n, "alpha": (None if n == "ols" else selection[n]["selected_alpha"]),
                           "intercept_mpa": float(full[n].named_steps["model"].intercept_),
                           "coef_l2": float(np.sqrt((coef[f"coef_{n}"] ** 2).sum())),
                           "coef_l1": float(coef[f"coef_{n}"].abs().sum()),
                           "n_zero_coef": int((coef[f"coef_{n}"] == 0).sum()),
                           "train_rmse_618_in_sample": train_rmse[n],
                           "fit_runtime_warnings": finfo[n]["fit_runtime_warnings"],
                           "predict_runtime_warnings": finfo[n]["predict_runtime_warnings"],
                           "lasso_n_iter": int(full[n].named_steps["model"].n_iter_) if n == "lasso" else None}
                          for n in full])
    pair_r = float(tr[PAIR[0]].corr(tr[PAIR[1]]))
    check(f"Q3(a) strongest pair {PAIR[0]}-{PAIR[1]}: Pearson r on the 618 train rows matches Q3(a) (-0.668)",
          round(pair_r, 3) == -0.668, f"r={pair_r:.4f}")

    # ---- write ---------------------------------------------------------------------------------
    fm.to_csv(out / "q3d_fold_metrics.csv", index=False)
    sm.to_csv(out / "q3d_summary.csv", index=False)
    ref.to_csv(out / "q3d_q3b_reference_check.csv", index=False)
    coef.to_csv(out / "q3d_coefficients_standardised.csv", index=False)
    norms.to_csv(out / "q3d_coefficient_norms.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "q3d_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    selection["full_train_fit"] = {"rows": 618, "pair": list(PAIR), "pair_pearson_r_train": pair_r,
                                   "norms": norms.astype(object).where(norms.notna(), None).to_dict("records")}
    js = {"allow_nan": False, "default": lambda o: o.item() if hasattr(o, "item") else str(o)}
    with open(out / "q3d_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, **js)
    report = {
        "question": "Q3(d) Ridge / Lasso alpha by group CV (train only) and standardised coefficient comparison",
        "grids": {k: v.tolist() for k, v in GRIDS.items()}, "lasso": {"max_iter": LASSO_MAX_ITER, "tol": LASSO_TOL},
        "rows_used": "618 train rows, 5 saved group folds; validation and test not used",
        "selection": selection, "warnings_total": {
            "cv_fit_runtime": int(fm.fit_runtime_warnings.sum()), "cv_predict_runtime": int(fm.predict_runtime_warnings.sum()),
            "cv_convergence": int(fm.convergence_warnings.sum())},
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {C.SOURCES["concrete"]["zip_name"]: sha256_file(C.RAW_DIR / C.SOURCES["concrete"]["zip_name"]),
                          "concrete_splits.csv": sha256_file(C.SPLIT_DIR / "concrete_splits.csv"),
                          **{f: sha256_file(Q3B / f) for f in ("q3b_oof_predictions.csv", "q3b_fold_metrics.csv",
                                                               "q3b_summary.csv")}},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    with open(out / "q3d_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, **js)

    pd.set_option("display.width", 250)
    print("\n", sm.drop(columns=["grid_order", "n_folds"]).round(4).to_string(index=False))
    print("\n", ref.to_string(index=False))
    print("\n", coef.round(4).to_string(index=False))
    print("\n", norms.round(4).to_string(index=False))
    print("\n", json.dumps({k: v for k, v in selection.items() if k in GRIDS}, indent=1, **js))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
