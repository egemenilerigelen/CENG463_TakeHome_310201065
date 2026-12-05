"""Q3(b) five baseline regressors with fixed settings on the 5 saved concrete train folds.

Candidates (all on the same eight inputs, target strength_mpa in MPa):
    dummy_mean   DummyRegressor(strategy="mean")                         raw inputs
    ols          make_concrete_scaler() -> LinearRegression()
    ridge_a1     make_concrete_scaler() -> Ridge(alpha=1)
    lasso_a0.1   make_concrete_scaler() -> Lasso(alpha=0.1, max_iter=100000, tol=1e-5)
    tree_d4      DecisionTreeRegressor(max_depth=4, random_state=463)    raw inputs
A fresh (cloned) estimator / pipeline is fit on each fold's fit rows; the scaler of
the linear pipelines is therefore learned from fit rows only. Only the 618 train
rows' inputs and targets are used; validation and test rows contribute nothing.

Outputs: per-fold MAE / RMSE / R^2, their unweighted mean and sample SD over the
5 folds, 618 out-of-fold predictions per model, a fit log (incl. Lasso
convergence) and integrity checks. This is a fixed-setting training-CV
comparison: no tuning (tree depth: Q3(c), alpha: Q3(d), validation: Q3(e)).

Usage: python scripts/q3b_baselines.py [--out-dir DIR]   (default: outputs/q3b)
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
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import concrete_train_folds, load_concrete, load_concrete_membership, sha256_file  # noqa: E402
from ceng463.preprocess import make_concrete_scaler  # noqa: E402

FEATS = list(C.CONCRETE_FEATURES)
TARGET = C.CONCRETE_TARGET
ID_COLS = ["row_id", "mix_group", "split_group", "cv_fold"]     # passed to the linear pipelines to prove they are dropped
LASSO_MAX_ITER = 100000
MODELS = {
    "dummy_mean": (DummyRegressor(strategy="mean"), False),
    "ols": (Pipeline([("scale", make_concrete_scaler()), ("model", LinearRegression())]), True),
    "ridge_a1": (Pipeline([("scale", make_concrete_scaler()), ("model", Ridge(alpha=1.0))]), True),
    "lasso_a0.1": (Pipeline([("scale", make_concrete_scaler()),
                             ("model", Lasso(alpha=0.1, max_iter=LASSO_MAX_ITER, tol=1e-5))]), True),
    "tree_d4": (DecisionTreeRegressor(max_depth=4, random_state=C.SEED), False),
}
METRICS = ("mae", "rmse", "r2")

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q3b", help="output directory (default: outputs/q3b)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---- data: membership for all rows, inputs/target for train rows only ----------------------
    raw = load_concrete()
    mem = load_concrete_membership()
    train_ids = mem.loc[mem.split == "train", "row_id"].sort_values().to_numpy()
    tr = (raw.set_index("row_id").loc[train_ids, FEATS + [TARGET]]
          .join(mem.set_index("row_id")[["mix_group", "split_group", "cv_fold"]]))
    tr.insert(0, "row_id", tr.index)
    check("analysis frame = 618 train rows, no missing/non-finite input or target",
          len(tr) == 618 and np.isfinite(tr[FEATS + [TARGET]].to_numpy(dtype=float)).all())

    # ---- CV loop ------------------------------------------------------------------------------
    fold_rows, fit_rows, preds = [], [], []
    for k, fit_ids, cv_ids in concrete_train_folds(mem):
        fit, cv = tr.loc[fit_ids], tr.loc[cv_ids]
        g_int = len(set(fit.split_group) & set(cv.split_group))
        r_int = len(set(fit_ids) & set(cv_ids))
        all_train = set(fit_ids) <= set(train_ids) and set(cv_ids) <= set(train_ids)
        for name, (proto, scaled) in MODELS.items():
            est = clone(proto)
            cols = FEATS + ID_COLS if scaled else FEATS
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", ConvergenceWarning)
                warnings.simplefilter("always", RuntimeWarning)
                est.fit(fit[cols], fit[TARGET])
            n_conv_warn = sum(issubclass(x.category, ConvergenceWarning) for x in w)
            n_fit_rt_warn = sum(issubclass(x.category, RuntimeWarning) for x in w)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", RuntimeWarning)
                p = est.predict(cv[cols])
            n_rt_warn = sum(issubclass(x.category, RuntimeWarning) for x in w)
            model = est.named_steps["model"] if scaled else est
            if scaled:   # BLAS-free recomputation of the linear prediction (einsum), see predict_runtime_warnings
                Z = est.named_steps["scale"].transform(cv[cols])
                p_manual = np.einsum("ij,j->i", Z, model.coef_) + model.intercept_
                max_pred_diff = float(np.abs(p - p_manual).max())
            else:
                max_pred_diff = None
            rec = {"model": name, "fold": k, "n_fit": len(fit_ids), "n_cv_val": len(cv_ids),
                   "split_group_intersection": g_int, "row_intersection": r_int, "rows_all_train": all_train,
                   "model_n_features_in": int(model.n_features_in_), "convergence_warnings": n_conv_warn,
                   "fit_runtime_warnings": n_fit_rt_warn,
                   "predict_runtime_warnings": n_rt_warn, "predictions_finite": bool(np.isfinite(p).all()),
                   "max_abs_diff_vs_einsum_prediction": max_pred_diff}
            if scaled:
                sc = est.named_steps["scale"]
                ss = sc.named_transformers_["scale"]
                rec.update({"input_columns_ok": list(ss.feature_names_in_) == FEATS
                            and list(sc.get_feature_names_out()) == FEATS,
                            "scaler_n_samples_seen": int(np.max(ss.n_samples_seen_)),
                            "scaler_fit_rows_ok": bool(np.all(ss.n_samples_seen_ == len(fit_ids)))
                            and np.allclose(ss.mean_, fit[FEATS].mean().to_numpy(), rtol=0, atol=1e-9)})
            else:
                rec.update({"input_columns_ok": list(model.feature_names_in_) == FEATS,
                            "scaler_n_samples_seen": None, "scaler_fit_rows_ok": None})
            if name.startswith("lasso"):
                rec.update({"lasso_n_iter": int(model.n_iter_), "lasso_max_iter": LASSO_MAX_ITER,
                            "lasso_dual_gap": float(model.dual_gap_),
                            "lasso_n_zero_coef": int((model.coef_ == 0).sum())})
            if name == "dummy_mean":
                rec["dummy_constant"] = float(model.constant_.ravel()[0])
                rec["fit_target_mean"] = float(fit[TARGET].mean())
            if name == "tree_d4":
                rec.update({"tree_depth": int(model.get_depth()), "tree_n_leaves": int(model.get_n_leaves())})
            fit_rows.append(rec)
            y = cv[TARGET].to_numpy()
            fold_rows.append({"model": name, "fold": k, "n_cv_val": len(cv_ids),
                              "mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))),
                              "r2": r2_score(y, p)})
            preds.append(pd.DataFrame({"model": name, "row_id": cv_ids, "cv_fold": cv.cv_fold.to_numpy(),
                                       "split_group": cv.split_group.to_numpy(), "y_true_mpa": y, "y_pred_mpa": p}))

    fits = pd.DataFrame(fit_rows)
    folds = pd.DataFrame(fold_rows)
    order = {m: i for i, m in enumerate(MODELS)}
    oof = (pd.concat(preds, ignore_index=True)
           .assign(_o=lambda d: d.model.map(order)).sort_values(["_o", "row_id"]).drop(columns="_o")
           .reset_index(drop=True))

    # ---- fit integrity -------------------------------------------------------------------------
    check("5 folds x 5 models fitted; fit + CV-validation = 618 rows per fold",
          len(fits) == 25 and ((fits.n_fit + fits.n_cv_val) == 618).all(), fits.groupby("fold").n_cv_val.first().tolist())
    check("every fit: split_group and row intersection fit vs CV-validation = 0; all rows from train",
          (fits.split_group_intersection == 0).all() and (fits.row_intersection == 0).all() and fits.rows_all_train.all())
    check("every model sees exactly the 8 inputs (linear pipelines drop row_id, groups and fold)",
          fits.input_columns_ok.all() and (fits.model_n_features_in == 8).all())
    lin = fits[fits.model.isin([m for m, (_, s) in MODELS.items() if s])]
    check("linear pipelines: scaler learned from the fold's fit rows (n_samples_seen_, mean_)",
          lin.scaler_fit_rows_ok.astype(bool).all() and (lin.scaler_n_samples_seen == lin.n_fit).all())
    la = fits[fits.model.str.startswith("lasso")]
    check("Lasso converged in every fold (no ConvergenceWarning, n_iter_ < max_iter)",
          (la.convergence_warnings == 0).all() and (la.lasso_n_iter < LASSO_MAX_ITER).all(),
          f"n_iter={la.lasso_n_iter.tolist()}")
    check("no ConvergenceWarning for any model", (fits.convergence_warnings == 0).all())
    check("all predictions finite; linear predictions == BLAS-free einsum recomputation (despite any matmul RuntimeWarning)",
          fits.predictions_finite.all() and (lin.max_abs_diff_vs_einsum_prediction <= 1e-9).all(),
          f"runtime warnings by model: {fits.groupby('model', sort=False).predict_runtime_warnings.sum().to_dict()}; "
          f"max |diff|={lin.max_abs_diff_vs_einsum_prediction.max():.1e}")

    # ---- write predictions, then verify from the saved file --------------------------------------
    oof.to_csv(out / "q3b_oof_predictions.csv", index=False)
    saved = pd.read_csv(out / "q3b_oof_predictions.csv", float_precision="round_trip")
    memi = mem.set_index("row_id")
    ok = True
    for name in MODELS:
        s = saved[saved.model == name]
        ok &= (len(s) == 618 and s.row_id.is_unique and set(s.row_id) == set(train_ids)
               and (s.cv_fold.to_numpy() == memi.loc[s.row_id, "cv_fold"].to_numpy()).all()
               and (s.split_group.to_numpy() == memi.loc[s.row_id, "split_group"].to_numpy()).all()
               and np.allclose(s.y_true_mpa.to_numpy(), tr.loc[s.row_id, TARGET].to_numpy(), rtol=0, atol=0)
               and np.isfinite(s.y_pred_mpa).all())
    check("saved OOF: 618/618 unique train rows per model; cv_fold, split_group and true MPa match membership/raw", ok)
    check("saved OOF predictions round-trip exactly (CSV == in-memory)",
          np.array_equal(saved.y_pred_mpa.to_numpy(), oof.y_pred_mpa.to_numpy()))

    d = saved[saved.model == "dummy_mean"]
    dmax = 0.0
    for k, fit_ids, _ in concrete_train_folds(mem):
        mu = tr.loc[fit_ids, TARGET].to_numpy().mean()
        dmax = max(dmax, float(np.abs(d.loc[d.cv_fold == k, "y_pred_mpa"].to_numpy() - mu).max()))
    check("Dummy predicts the fold's fit-row target mean for every CV-validation row", dmax <= 1e-9, f"max |diff|={dmax:.1e}")

    rec_rows = []
    for (name, k), s in saved.groupby(["model", "cv_fold"]):
        e = s.y_true_mpa.to_numpy() - s.y_pred_mpa.to_numpy()
        yt = s.y_true_mpa.to_numpy()
        rec_rows.append({"model": name, "fold": k, "mae_re": np.abs(e).mean(), "rmse_re": np.sqrt((e ** 2).mean()),
                         "r2_re": 1 - (e ** 2).sum() / ((yt - yt.mean()) ** 2).sum()})
    recomp = folds.merge(pd.DataFrame(rec_rows), on=["model", "fold"], validate="one_to_one")
    mdiff = max(float(np.abs(recomp[m] - recomp[f"{m}_re"]).max()) for m in METRICS)
    check("fold MAE / RMSE / R^2 recomputed from the saved OOF file (numpy formulas) == reported", mdiff <= 1e-9,
          f"max |diff|={mdiff:.1e}")

    # ---- summary: unweighted mean and sample SD over the 5 folds ---------------------------------
    srows = []
    for name in MODELS:
        f = folds[folds.model == name]
        r = {"model": name, "n_folds": len(f)}
        for m in METRICS:
            r[f"{m}_mean"], r[f"{m}_sd_sample"] = f[m].mean(), f[m].std(ddof=1)
            r[f"{m}_min"], r[f"{m}_max"] = f[m].min(), f[m].max()
        srows.append(r)
    summary = pd.DataFrame(srows)
    summary["rank_rmse_mean"] = summary.rmse_mean.rank(method="min").astype(int)
    summary_matches = True
    for row in summary.itertuples(index=False):
        recomputed = recomp.loc[recomp.model == row.model]
        for metric in METRICS:
            values = recomputed[f"{metric}_re"].to_numpy()
            recorded = [getattr(row, f"{metric}_mean"), getattr(row, f"{metric}_sd_sample")]
            expected = [values.mean(), values.std(ddof=1)]
            summary_matches &= np.allclose(recorded, expected, rtol=0, atol=1e-9)
    check("summary mean / sample SD recomputed from OOF-derived fold scores (5 folds per model)",
          (summary.n_folds == 5).all() and summary_matches)

    # ---- write ---------------------------------------------------------------------------------
    folds.to_csv(out / "q3b_fold_metrics.csv", index=False)
    summary.to_csv(out / "q3b_summary.csv", index=False)
    fits.to_csv(out / "q3b_fit_log.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "q3b_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q3(b) five baseline regressors, fixed settings, 5 saved group folds of the 618 train rows",
        "models": {n: str(p) for n, (p, _) in MODELS.items()},
        "target": f"{TARGET} (MPa)", "inputs": FEATS,
        "metrics": "per-fold MAE, RMSE (MPa) and R^2 (sklearn, R^2 relative to the CV-fold mean); "
                   "summary = unweighted mean and sample SD (ddof=1) over 5 folds",
        "rows_used": "618 train rows; validation and test not used",
        "summary": summary.to_dict("records"), "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {C.SOURCES["concrete"]["zip_name"]: sha256_file(C.RAW_DIR / C.SOURCES["concrete"]["zip_name"]),
                          "concrete_splits.csv": sha256_file(C.SPLIT_DIR / "concrete_splits.csv")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    with open(out / "q3b_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    pd.set_option("display.width", 220)
    print("\n", folds.round(4).to_string(index=False))
    print("\n", summary.round(4).to_string(index=False))
    print("\n", fits.drop(columns=["rows_all_train"]).round(6).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
