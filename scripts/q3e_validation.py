"""Q3(e) validation evaluation of the five frozen regressors and residual analysis.

Frozen candidates (settings read from the saved selection files, never tuned here):
    dummy_mean   DummyRegressor(strategy="mean")                                    raw inputs
    ols          Pipeline(make_concrete_scaler(), LinearRegression())
    ridge        Pipeline(make_concrete_scaler(), Ridge(alpha))       alpha <- outputs/q3d/q3d_selection.json
    lasso        Pipeline(make_concrete_scaler(), Lasso(alpha, max_iter=1e5, tol=1e-5))   (same file)
    tree         DecisionTreeRegressor(max_depth, random_state=463)   max_depth <- outputs/q3c/q3c_selection.json
Each candidate is fit once on the 618 saved train rows (8 inputs, target MPa); the scaler
is learned on those 618 rows inside the pipeline. The 206 validation rows are predicted
once. residual = true - prediction (positive = under-prediction).

Validation scores are descriptive only: no setting is changed after seeing them. The
CV leader among the five frozen candidates (by saved train CV RMSE) is the depth-12
tree; its five largest |validation residuals| (ties -> smaller row_id) are tabulated
with age, mix components, group membership and the leaf's training rows.
The concrete test partition is not selected anywhere (membership only).

Usage: python scripts/q3e_validation.py [--out-dir DIR]   (default: outputs/q3e)
Exit status 1 if any check fails.
"""
import argparse
import json
import platform
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.dummy import DummyRegressor  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import Lasso, LinearRegression, Ridge  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import load_concrete, load_concrete_membership, sha256_file  # noqa: E402
from ceng463.preprocess import make_concrete_scaler  # noqa: E402

FEATS = list(C.CONCRETE_FEATURES)
COMPONENTS = list(C.CONCRETE_COMPONENTS)
TARGET = C.CONCRETE_TARGET
ID_COLS = ["row_id", "mix_group", "split_group"]      # passed in to prove the scaler drops them
LASSO_MAX_ITER, LASSO_TOL = 100000, 1e-5
Q3B, Q3C, Q3D = C.OUT_DIR / "q3b", C.OUT_DIR / "q3c", C.OUT_DIR / "q3d"
MODELS = ["dummy_mean", "ols", "ridge", "lasso", "tree"]
LINEAR = ["ols", "ridge", "lasso"]
TOP_K = 5

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def frozen_settings():
    """Read the frozen settings and the train-CV RMSE of each candidate from the saved Q3(b-d) outputs."""
    with open(Q3D / "q3d_selection.json", encoding="utf-8") as f:
        sd = json.load(f)
    with open(Q3C / "q3c_selection.json", encoding="utf-8") as f:
        sc = json.load(f)
    rd = lambda p: pd.read_csv(p, float_precision="round_trip")  # noqa: E731
    b, c, d = rd(Q3B / "q3b_summary.csv").set_index("model"), rd(Q3C / "q3c_summary.csv"), rd(Q3D / "q3d_summary.csv")
    c = c.set_index(c.max_depth.astype(str))
    d = d.set_index("candidate_id")
    depth = int(sc["selected_max_depth"])
    rows = [
        {"model": "dummy_mean", "setting": "strategy=mean", "alpha": None, "max_depth": None,
         "setting_source": "fixed (Q3(b))", "cv_source": "outputs/q3b/q3b_summary.csv [dummy_mean]",
         "cv_rmse_mean": b.loc["dummy_mean", "rmse_mean"], "cv_rmse_sd_sample": b.loc["dummy_mean", "rmse_sd_sample"]},
        {"model": "ols", "setting": "no penalty", "alpha": None, "max_depth": None,
         "setting_source": "fixed (Q3(b))", "cv_source": "outputs/q3b/q3b_summary.csv [ols]",
         "cv_rmse_mean": b.loc["ols", "rmse_mean"], "cv_rmse_sd_sample": b.loc["ols", "rmse_sd_sample"]},
    ]
    for fam in ("ridge", "lasso"):
        s = sd[fam]
        rows.append({"model": fam, "setting": f"alpha={s['selected_alpha']!r}", "alpha": s["selected_alpha"],
                     "max_depth": None, "setting_source": f"outputs/q3d/q3d_selection.json [{fam}.selected_alpha]",
                     "cv_source": f"outputs/q3d/q3d_summary.csv [{s['candidate_id']}]",
                     "cv_rmse_mean": d.loc[s["candidate_id"], "rmse_mean"],
                     "cv_rmse_sd_sample": d.loc[s["candidate_id"], "rmse_sd_sample"],
                     "json_rmse_mean": s["rmse_mean"]})
    rows.append({"model": "tree", "setting": f"max_depth={depth}, random_state={C.SEED}", "alpha": None,
                 "max_depth": depth, "setting_source": "outputs/q3c/q3c_selection.json [selected_max_depth]",
                 "cv_source": f"outputs/q3c/q3c_summary.csv [max_depth={depth}]",
                 "cv_rmse_mean": c.loc[str(depth), "cv_val_rmse_mean"],
                 "cv_rmse_sd_sample": c.loc[str(depth), "cv_val_rmse_sd_sample"],
                 "json_rmse_mean": sc["cv_val_rmse_mean"]})
    fr = pd.DataFrame(rows)
    fr["cv_rank"] = fr.cv_rmse_mean.rank(method="min").astype(int)
    return fr, sd, sc


def make_model(name, fr):
    s = fr.set_index("model")
    if name == "dummy_mean":
        return DummyRegressor(strategy="mean")
    if name == "tree":
        return DecisionTreeRegressor(max_depth=int(s.loc["tree", "max_depth"]), random_state=C.SEED)
    m = {"ols": lambda: LinearRegression(),
         "ridge": lambda: Ridge(alpha=float(s.loc["ridge", "alpha"])),
         "lasso": lambda: Lasso(alpha=float(s.loc["lasso", "alpha"]), max_iter=LASSO_MAX_ITER, tol=LASSO_TOL)}[name]()
    return Pipeline([("scale", make_concrete_scaler()), ("model", m)])


def fit_predict(est, X_fit, y_fit, X_eval):
    """Fit and predict with ConvergenceWarning, fit RuntimeWarning and predict RuntimeWarning counted separately."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", RuntimeWarning)
        est.fit(X_fit, y_fit)
    conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    fit_rt = sum(issubclass(x.category, RuntimeWarning) for x in w)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        p = est.predict(X_eval)
    pred_rt = sum(issubclass(x.category, RuntimeWarning) for x in w)
    return p, {"convergence_warnings": conv, "fit_runtime_warnings": fit_rt, "predict_runtime_warnings": pred_rt,
               "predictions_finite": bool(np.isfinite(p).all())}


def einsum_pred(pipe, X):
    m = pipe.named_steps["model"]
    return np.einsum("ij,j->i", pipe.named_steps["scale"].transform(X), m.coef_) + m.intercept_


def ridge_normal_equations(pipe, X_fit, y_fit, alpha):
    Z = pipe.named_steps["scale"].transform(X_fit)
    y = np.asarray(y_fit, dtype=float)
    zm, ym = Z.mean(axis=0), y.mean()
    Zc, yc = Z - zm, y - ym
    w = np.linalg.solve(np.einsum("ni,nj->ij", Zc, Zc) + alpha * np.eye(Z.shape[1]), np.einsum("ni,n->i", Zc, yc))
    m = pipe.named_steps["model"]
    return float(np.abs(m.coef_ - w).max()), float(abs(m.intercept_ - (ym - zm @ w)))


def save_fig(fig, out, stem):
    fig.savefig(out / f"{stem}.png", dpi=150, metadata={"Software": None})
    fig.savefig(out / f"{stem}.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q3e", help="output directory (default: outputs/q3e)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---- frozen settings ------------------------------------------------------------------------
    fr, sd, sc = frozen_settings()
    check("frozen settings: Ridge/Lasso alpha taken at full precision from q3d_selection.json; tree max_depth=12 "
          "from q3c_selection.json, seed 463",
          float(fr.set_index("model").loc["ridge", "alpha"]) == sd["ridge"]["selected_alpha"] == 3.1622776601683795
          and float(fr.set_index("model").loc["lasso", "alpha"]) == sd["lasso"]["selected_alpha"] == 0.03162277660168379
          and int(fr.set_index("model").loc["tree", "max_depth"]) == 12 and C.SEED == 463)
    lin = fr.dropna(subset=["json_rmse_mean"])
    check("CV RMSE of Ridge/Lasso/tree in the summary tables == the selection JSONs",
          np.allclose(lin.cv_rmse_mean, lin.json_rmse_mean.astype(float), rtol=0, atol=1e-12))
    leader = fr.sort_values(["cv_rmse_mean", "model"]).iloc[0]
    check("train-CV leader among the five frozen candidates is the depth-12 tree (validation not used for this)",
          leader.model == "tree", f"CV RMSE {leader.cv_rmse_mean:.4f} MPa")

    # ---- data: train + validation only ---------------------------------------------------------------
    raw = load_concrete()
    mem = load_concrete_membership()
    tr_ids = mem.loc[mem.split == "train", "row_id"].sort_values().to_numpy()
    va_ids = mem.loc[mem.split == "val", "row_id"].sort_values().to_numpy()
    te_ids = set(mem.loc[mem.split == "test", "row_id"])
    memi = mem.set_index("row_id")
    frame = lambda ids: (raw.set_index("row_id").loc[ids, FEATS + [TARGET]]  # noqa: E731
                         .join(memi[["mix_group", "split_group"]]).reset_index())
    tr, va = frame(tr_ids), frame(va_ids)
    cols = FEATS + ID_COLS
    check("partitions: 618 train rows (fit), 206 validation rows (evaluation); no test row selected",
          len(tr) == 618 and len(va) == 206 and not (set(tr.row_id) | set(va.row_id)) & te_ids
          and np.isfinite(tr[FEATS + [TARGET]].to_numpy(float)).all() and np.isfinite(va[FEATS + [TARGET]].to_numpy(float)).all())
    sg_x = set(tr.split_group) & set(va.split_group)
    mg_x = set(tr.mix_group) & set(va.mix_group)
    mix_x = set(map(tuple, tr[COMPONENTS].round(6).to_numpy())) & set(map(tuple, va[COMPONENTS].round(6).to_numpy()))
    check("train-validation disjointness: split_group, mix_group, identical 7-component mix all empty",
          not sg_x and not mg_x and not mix_x, f"|sg|={len(sg_x)}, |mg|={len(mg_x)}, |mix|={len(mix_x)}")

    # ---- fit once on 618 train rows, predict 206 validation rows --------------------------------------
    est, preds, fitlog = {}, {}, []
    for name in MODELS:
        e = make_model(name, fr)
        X_fit, X_va = (tr[cols], va[cols]) if name in LINEAR else (tr[FEATS], va[FEATS])
        p, info = fit_predict(e, X_fit, tr[TARGET], X_va)
        est[name], preds[name] = e, p
        rec = {"model": name, "n_fit": len(tr), "n_validation": len(va), **info}
        if name in LINEAR:
            pe = einsum_pred(e, X_va)
            ct = e.named_steps["scale"]
            ss = ct.named_transformers_["scale"]
            rec.update({"max_abs_diff_vs_einsum_prediction": float(np.abs(p - pe).max()),
                        "scaler_rows_seen": int(np.max(ss.n_samples_seen_)),
                        "scaler_mean_matches_train": bool(np.allclose(ss.mean_, tr[FEATS].mean().to_numpy(), rtol=0, atol=1e-9)),
                        "inputs_ok": list(ss.feature_names_in_) == FEATS and list(ct.get_feature_names_out()) == FEATS,
                        "train_rmse_in_sample": float(np.sqrt(mean_squared_error(tr[TARGET], einsum_pred(e, X_fit))))})
            if name == "lasso":
                rec["lasso_n_iter"] = int(e.named_steps["model"].n_iter_)
            if name == "ridge":
                rec["ridge_max_abs_coef_diff_vs_normal_eq"], rec["ridge_abs_intercept_diff_vs_normal_eq"] = \
                    ridge_normal_equations(e, X_fit, tr[TARGET], float(e.named_steps["model"].alpha))
        else:
            rec["train_rmse_in_sample"] = float(np.sqrt(mean_squared_error(tr[TARGET], e.predict(X_fit))))
        if name == "tree":
            leaf_val = e.tree_.value[e.apply(X_va), 0, 0]
            rec.update({"tree_realised_depth": int(e.get_depth()), "tree_n_leaves": int(e.get_n_leaves()),
                        "max_abs_diff_vs_leaf_value": float(np.abs(p - leaf_val).max())})
        fitlog.append(rec)
    fl = pd.DataFrame(fitlog).set_index("model")

    check("fitted settings == frozen settings (Ridge/Lasso alpha, tree max_depth/random_state, dummy strategy)",
          est["ridge"].named_steps["model"].alpha == sd["ridge"]["selected_alpha"]
          and est["lasso"].named_steps["model"].alpha == sd["lasso"]["selected_alpha"]
          and est["tree"].get_params()["max_depth"] == 12 and est["tree"].get_params()["random_state"] == C.SEED
          and est["dummy_mean"].strategy == "mean")
    check("linear models: scaler fit on the 618 train rows (n and mean), identical across OLS/Ridge/Lasso; 8 inputs only",
          all(fl.loc[n, "scaler_rows_seen"] == 618 and fl.loc[n, "scaler_mean_matches_train"] and fl.loc[n, "inputs_ok"]
              for n in LINEAR)
          and all(np.array_equal(est[n].named_steps["scale"].named_transformers_["scale"].scale_,
                                 est["ols"].named_steps["scale"].named_transformers_["scale"].scale_) for n in LINEAR))
    check("dummy predicts the 618-row train target mean for every validation row",
          np.array_equal(preds["dummy_mean"], np.full(len(va), tr[TARGET].mean())), f"mean={tr[TARGET].mean():.4f} MPa")
    check("all predictions finite; linear == einsum (<= 1e-9); tree == leaf values; Lasso converged; "
          "Ridge == normal-equation solve (<= 1e-9)",
          fl.predictions_finite.all() and (fl.loc[LINEAR, "max_abs_diff_vs_einsum_prediction"] <= 1e-9).all()
          and fl.loc["tree", "max_abs_diff_vs_leaf_value"] == 0
          and fl.loc["lasso", "convergence_warnings"] == 0 and fl.loc["lasso", "lasso_n_iter"] < LASSO_MAX_ITER
          and fl.loc["ridge", "ridge_max_abs_coef_diff_vs_normal_eq"] <= 1e-9
          and fl.loc["ridge", "ridge_abs_intercept_diff_vs_normal_eq"] <= 1e-9,
          f"max einsum diff={fl.loc[LINEAR, 'max_abs_diff_vs_einsum_prediction'].max():.1e}")
    q3d = pd.read_csv(Q3D / "q3d_coefficients_standardised.csv", float_precision="round_trip")
    coef_diff = max(float(np.abs(est[n].named_steps["model"].coef_ - q3d[f"coef_{n}"].to_numpy()).max()) for n in LINEAR)
    check("full-train OLS/Ridge/Lasso coefficients reproduce Q3(d) (same 618 rows, same settings; <= 1e-9)",
          coef_diff <= 1e-9, f"max |diff|={coef_diff:.1e}")

    # ---- predictions table: write, read back, verify -----------------------------------------------
    pt = pd.concat([pd.DataFrame({"model": n, "row_id": va.row_id.to_numpy(), "split_group": va.split_group.to_numpy(),
                                  "y_true_mpa": va[TARGET].to_numpy(), "y_pred_mpa": preds[n],
                                  "residual_mpa": va[TARGET].to_numpy() - preds[n]}) for n in MODELS], ignore_index=True)
    pt.to_csv(out / "q3e_validation_predictions.csv", index=False)
    sv = pd.read_csv(out / "q3e_validation_predictions.csv", float_precision="round_trip")
    check("saved predictions round-trip exactly", sv.equals(pt))
    rawi = raw.set_index("row_id")
    cov = all(len(s) == 206 and s.row_id.is_unique and set(s.row_id) == set(va_ids)
              and (memi.loc[s.row_id, "split"] == "val").all()
              and np.array_equal(s.split_group.to_numpy(), memi.loc[s.row_id, "split_group"].to_numpy())
              and np.array_equal(s.y_true_mpa.to_numpy(), rawi.loc[s.row_id, TARGET].to_numpy())
              for _, s in sv.groupby("model"))
    check("coverage 206/206 unique validation rows for each of the 5 models; split_group and true MPa match "
          "membership/raw", cov and sorted(sv.model.unique()) == sorted(MODELS))
    check("residual = true - prediction exactly in the saved table",
          np.array_equal(sv.residual_mpa.to_numpy(), sv.y_true_mpa.to_numpy() - sv.y_pred_mpa.to_numpy()))

    # ---- metrics from the saved table -------------------------------------------------------------
    met = []
    for n in MODELS:
        s = sv[sv.model == n]
        r, y = s.residual_mpa.to_numpy(), s.y_true_mpa.to_numpy()
        f = fr.set_index("model").loc[n]
        met.append({"model": n, "setting": f.setting, "n_validation": len(s),
                    "val_mae_mpa": float(np.abs(r).mean()), "val_rmse_mpa": float(np.sqrt((r ** 2).mean())),
                    "val_r2": float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()),
                    "val_mean_residual_mpa": float(r.mean()), "val_max_abs_residual_mpa": float(np.abs(r).max()),
                    "val_share_positive_residual": float((r > 0).mean()),
                    "train_rmse_in_sample_mpa": fl.loc[n, "train_rmse_in_sample"],
                    "cv_rmse_mean_mpa": f.cv_rmse_mean, "cv_rmse_sd_sample_mpa": f.cv_rmse_sd_sample, "cv_rank": f.cv_rank,
                    "val_minus_cv_rmse_mpa": float(np.sqrt((r ** 2).mean())) - f.cv_rmse_mean,
                    "mae_sklearn_in_memory": mean_absolute_error(va[TARGET], preds[n]),
                    "rmse_sklearn_in_memory": float(np.sqrt(mean_squared_error(va[TARGET], preds[n]))),
                    "r2_sklearn_in_memory": r2_score(va[TARGET], preds[n])})
    met = pd.DataFrame(met)
    met["val_rmse_rank_descriptive"] = met.val_rmse_mpa.rank(method="min").astype(int)
    dm = max(float(np.abs(met[f"val_{a}"] - met[f"{b}_sklearn_in_memory"]).max())
             for a, b in (("mae_mpa", "mae"), ("rmse_mpa", "rmse"), ("r2", "r2")))
    check("validation MAE/RMSE/R2 recomputed from the saved table == sklearn on in-memory predictions (<= 1e-12)",
          dm <= 1e-12, f"max |diff|={dm:.1e}")

    # ---- top-5 |residual| of the CV-leading tree ------------------------------------------------------
    st = sv[sv.model == "tree"].assign(abs_residual_mpa=lambda d: d.residual_mpa.abs())
    top = st.sort_values(["abs_residual_mpa", "row_id"], ascending=[False, True]).head(TOP_K).reset_index(drop=True)
    vai = va.set_index("row_id")
    tree = est["tree"]
    leaf_tr = tree.apply(tr[FEATS])
    leaf_va = pd.Series(tree.apply(va[FEATS]), index=va.row_id)
    other = sv.pivot(index="row_id", columns="model", values="residual_mpa")
    vrows_mix = va.groupby("mix_group").row_id.apply(list)
    vrows_sg = va.groupby("split_group").row_id.apply(list)
    cell = va.groupby(COMPONENTS + ["age_days"]).row_id.transform("count")
    cell.index = va.row_id
    trec = []
    for i, t in top.iterrows():
        v = vai.loc[t.row_id]
        lf = leaf_va.loc[t.row_id]
        ly = tr.loc[leaf_tr == lf, TARGET]
        lr = tr.loc[leaf_tr == lf]
        sg_rows = vrows_sg.loc[v.split_group]
        mg_rows = vrows_mix.loc[v.mix_group]
        trec.append({
            "rank": i + 1, "row_id": int(t.row_id), "mix_group": int(v.mix_group), "split_group": int(v.split_group),
            "age_days": v.age_days, **{c: v[c] for c in COMPONENTS},
            "water_cement_ratio": v.water / v.cement,
            "y_true_mpa": t.y_true_mpa, "y_pred_mpa": t.y_pred_mpa, "residual_mpa": t.residual_mpa,
            "abs_residual_mpa": t.abs_residual_mpa,
            "sign": "positive: under-prediction" if t.residual_mpa > 0 else "negative: over-prediction",
            "leaf_n_train_rows": int(len(ly)), "leaf_train_min_mpa": float(ly.min()), "leaf_train_max_mpa": float(ly.max()),
            "leaf_train_ages": ";".join(str(int(a)) for a in sorted(lr.age_days.unique())),
            "leaf_train_split_groups": ";".join(str(int(g)) for g in sorted(lr.split_group.unique())),
            "leaf_train_row_ids": ";".join(str(int(r)) for r in sorted(lr.row_id)),
            "n_val_rows_same_split_group": len(sg_rows), "n_val_rows_same_mix_group": len(mg_rows),
            "val_ages_same_mix_group": ";".join(str(int(a)) for a in sorted(va.loc[va.mix_group == v.mix_group, "age_days"])),
            "n_val_rows_same_mix_and_age": int(cell.loc[t.row_id]),
            "n_top5_rows_same_mix_group": int((top.row_id.map(vai.mix_group) == v.mix_group).sum()),
            **{f"residual_{n}_mpa": other.loc[t.row_id, n] for n in MODELS if n != "tree"},
        })
    top5 = pd.DataFrame(trec)
    order_ok = (len(top5) == TOP_K and set(top5.row_id) <= set(va_ids)
                and all((a > b) or (a == b and r1 < r2) for a, b, r1, r2 in
                        zip(top5.abs_residual_mpa[:-1], top5.abs_residual_mpa[1:], top5.row_id[:-1], top5.row_id[1:]))
                and top5.abs_residual_mpa.min() >= st.abs_residual_mpa.drop(st.index[st.row_id.isin(top5.row_id)]).max())
    check("top-5 tree residuals from the saved table: |residual| descending, ties -> smaller row_id, none larger left out",
          order_ok, f"row_ids={top5.row_id.tolist()}")
    # all validation rows of the groups that appear in the top 5 (to see repeated groups)
    grp = (va[va.split_group.isin(top5.split_group)]
           .merge(other.reset_index(), on="row_id")
           .assign(in_top5=lambda d: d.row_id.isin(top5.row_id),
                   tree_leaf=lambda d: d.row_id.map(leaf_va))
           .rename(columns={TARGET: "y_true_mpa", **{n: f"residual_{n}_mpa" for n in MODELS}})
           .sort_values(["split_group", "mix_group", "age_days", "row_id"]).reset_index(drop=True))
    grp["tree_pred_mpa"] = grp.y_true_mpa - grp.residual_tree_mpa
    check("top-5 group table: every validation row of those split_groups, residuals match the saved table",
          set(grp.row_id) == set(va.row_id[va.split_group.isin(top5.split_group)])
          and np.allclose(grp.set_index("row_id").residual_tree_mpa.loc[top5.row_id], top5.residual_mpa, rtol=0, atol=0))

    # ---- plots from the saved table ---------------------------------------------------------------
    labels = {"dummy_mean": "Mean dummy", "ols": "OLS",
              "ridge": f"Ridge (alpha={sd['ridge']['selected_alpha']:.4g})",
              "lasso": f"Lasso (alpha={sd['lasso']['selected_alpha']:.4g})",
              "tree": f"Decision tree (max_depth={int(sc['selected_max_depth'])})"}
    mi = met.set_index("model")
    lo = float(np.floor(min(sv.y_true_mpa.min(), sv.y_pred_mpa.min()) / 5) * 5)
    hi = float(np.ceil(max(sv.y_true_mpa.max(), sv.y_pred_mpa.max()) / 5) * 5)
    rlim = float(np.ceil(sv.residual_mpa.abs().max() / 5) * 5)
    topset = set(top5.row_id)
    for stem, kind in (("q3e_pred_vs_actual", "pva"), ("q3e_residual_vs_pred", "rvp")):
        fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.6), sharex=True, sharey=True)
        for ax, n in zip(axes.ravel(), MODELS):
            s = sv[sv.model == n]
            hit = s.row_id.isin(topset).to_numpy() if n == "tree" else np.zeros(len(s), bool)
            if kind == "pva":
                xx, yy = s.y_true_mpa.to_numpy(), s.y_pred_mpa.to_numpy()
                ax.plot([lo, hi], [lo, hi], color="#555555", lw=1, ls="--", label="y = x")
            else:
                xx, yy = s.y_pred_mpa.to_numpy(), s.residual_mpa.to_numpy()
                ax.axhline(0, color="#555555", lw=1, ls="--", label="residual = 0")
            ax.scatter(xx[~hit], yy[~hit], s=13, alpha=0.6, color="#4C72B0", lw=0)
            if hit.any():
                ax.scatter(xx[hit], yy[hit], s=40, facecolors="none", edgecolors="#C44E52", lw=1.3,
                           label="top-5 |residual| (row_id)")
                lab = pd.DataFrame({"x": xx[hit].round(0), "y": yy[hit].round(0), "x0": xx[hit], "y0": yy[hit],
                                    "rid": s.row_id.to_numpy()[hit]}).sort_values("rid")
                for _, g in lab.groupby(["x", "y"], sort=True):
                    x0, y0 = g.x0.iloc[0], g.y0.iloc[0]
                    label_on_left = x0 > hi - 0.1 * (hi - lo) or (kind == "rvp" and len(g) > 1)
                    ax.annotate("/".join(str(int(r)) for r in g.rid), (x0, y0),
                                xytext=(-5 if label_on_left else 5, -3), textcoords="offset points",
                                ha="right" if label_on_left else "left", fontsize=7, color="#C44E52")
            ax.set_title(f"{labels[n]}\nval RMSE {mi.loc[n, 'val_rmse_mpa']:.2f}, MAE {mi.loc[n, 'val_mae_mpa']:.2f} MPa, "
                         f"R² {mi.loc[n, 'val_r2']:.4f}", fontsize=8.5)
            ax.grid(alpha=0.25, lw=0.5)
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")
            if kind == "pva":
                ax.set_aspect("equal", adjustable="box")
        axes.ravel()[-1].set_visible(False)
        for ax in axes.ravel()[:5]:
            ax.set_xlim(lo, hi)
            ax.set_ylim((lo, hi) if kind == "pva" else (-rlim, rlim))
            ax.tick_params(labelbottom=True, labelleft=True)
        xl, yl = (("Actual strength (MPa)", "Predicted strength (MPa)") if kind == "pva"
                  else ("Predicted strength (MPa)", "Residual = actual − predicted (MPa)"))
        for ax in axes.ravel()[:5]:
            ax.set_xlabel(xl, fontsize=8.5)
            ax.set_ylabel(yl, fontsize=8.5)
        fig.suptitle(("Predicted vs actual" if kind == "pva" else "Residual vs predicted")
                     + " on the 206 validation rows (models fit once on the 618 train rows; shared axes)", fontsize=10.5)
        fig.tight_layout()
        save_fig(fig, out, stem)
    pngs = [out / f"{s}.{e}" for s in ("q3e_pred_vs_actual", "q3e_residual_vs_pred") for e in ("png", "pdf")]
    check("plots written from the saved prediction table (2 figures x png/pdf, 5 panels each, shared axes)",
          all(p.exists() and p.stat().st_size > 0 for p in pngs))

    # ---- write -----------------------------------------------------------------------------------
    fr.drop(columns=["json_rmse_mean"]).to_csv(out / "q3e_frozen_candidates.csv", index=False)
    met.to_csv(out / "q3e_validation_metrics.csv", index=False)
    fl.reset_index().to_csv(out / "q3e_fit_log.csv", index=False)
    top5.to_csv(out / "q3e_tree_top5_residuals.csv", index=False)
    grp.to_csv(out / "q3e_tree_top5_group_rows.csv", index=False)
    check("test partition untouched: no test row_id in any output table",
          not (set(sv.row_id) | set(top5.row_id) | set(grp.row_id)) & te_ids)
    pd.DataFrame(checks).to_csv(out / "q3e_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    js = {"allow_nan": False, "default": lambda o: o.item() if hasattr(o, "item") else str(o)}
    report = {
        "question": "Q3(e) validation evaluation of the five frozen regressors and residual analysis",
        "rows_used": "fit: 618 train rows; evaluation: 206 validation rows; test partition not selected",
        "frozen_settings": fr.drop(columns=["json_rmse_mean"]).astype(object).where(fr.drop(columns=["json_rmse_mean"]).notna(), None).to_dict("records"),
        "cv_leader": {"model": leader.model, "cv_rmse_mean": leader.cv_rmse_mean},
        "validation_target": {"n": len(va), "mean_mpa": float(va[TARGET].mean()), "sd_mpa": float(va[TARGET].std()),
                              "min_mpa": float(va[TARGET].min()), "max_mpa": float(va[TARGET].max())},
        "validation_metrics": met[["model", "val_mae_mpa", "val_rmse_mpa", "val_r2", "val_mean_residual_mpa",
                                   "cv_rmse_mean_mpa", "val_rmse_rank_descriptive", "cv_rank"]].to_dict("records"),
        "top5_tree_row_ids": top5.row_id.tolist(),
        "warnings_total": {k: int(fl[k].sum()) for k in ("convergence_warnings", "fit_runtime_warnings",
                                                         "predict_runtime_warnings")},
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {C.SOURCES["concrete"]["zip_name"]: sha256_file(C.RAW_DIR / C.SOURCES["concrete"]["zip_name"]),
                          "concrete_splits.csv": sha256_file(C.SPLIT_DIR / "concrete_splits.csv"),
                          "q3b_summary.csv": sha256_file(Q3B / "q3b_summary.csv"),
                          "q3c_selection.json": sha256_file(Q3C / "q3c_selection.json"),
                          "q3c_summary.csv": sha256_file(Q3C / "q3c_summary.csv"),
                          "q3d_selection.json": sha256_file(Q3D / "q3d_selection.json"),
                          "q3d_summary.csv": sha256_file(Q3D / "q3d_summary.csv"),
                          "q3d_coefficients_standardised.csv": sha256_file(Q3D / "q3d_coefficients_standardised.csv")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    }
    with open(out / "q3e_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, **js)

    pd.set_option("display.width", 250)
    print("\n", fr.drop(columns=["json_rmse_mean"]).to_string(index=False))
    print("\n", met.drop(columns=[c for c in met if c.endswith("in_memory")]).round(4).to_string(index=False))
    print("\n", fl.round(4).to_string())
    print("\n", top5.round(3).T.to_string())
    print("\n", grp.round(3).to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
