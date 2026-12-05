"""Q3(c) decision-tree depth complexity curve on the 5 saved concrete train folds.

DecisionTreeRegressor(max_depth=d, random_state=463), all other settings at the
scikit-learn defaults used in Q3(b), eight raw inputs, target strength_mpa (MPa).
Grid d in [1, 2, 3, 4, 6, 8, 12, None]; None = unlimited depth. A fresh tree is
fit for every (depth, fold) on the fold's fit rows only. Only the 618 train rows'
values are used; the separate validation and test partitions are not touched.

Per (depth, fold): fit RMSE (on the fold's fit rows), CV-validation RMSE (on the
held-out fold), realised depth and number of leaves. Summary: unweighted mean and
sample SD over the 5 folds. Selection rule (fixed in docs/Q3.md): lowest mean
CV-validation RMSE; on an exact tie the shallower depth. max_depth=4 must
reproduce the audited Q3(b) tree (OOF predictions and fold metrics).

Usage: python scripts/q3c_tree_depth.py [--out-dir DIR]   (default: outputs/q3c)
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
from sklearn.metrics import mean_squared_error  # noqa: E402
from sklearn.tree import DecisionTreeRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ceng463 import config as C  # noqa: E402
from ceng463.data import concrete_train_folds, load_concrete, load_concrete_membership, sha256_file  # noqa: E402

FEATS = list(C.CONCRETE_FEATURES)
TARGET = C.CONCRETE_TARGET
DEPTHS = [1, 2, 3, 4, 6, 8, 12, None]
Q3B = C.OUT_DIR / "q3b"


def label(d):
    return "unlimited" if d is None else str(d)


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=C.OUT_DIR / "q3c", help="output directory (default: outputs/q3c)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    raw = load_concrete()
    mem = load_concrete_membership()
    train_ids = mem.loc[mem.split == "train", "row_id"].sort_values().to_numpy()
    tr = (raw.set_index("row_id").loc[train_ids, FEATS + [TARGET]]
          .join(mem.set_index("row_id")[["split_group", "cv_fold"]]))
    check("analysis frame = 618 train rows, finite inputs and target",
          len(tr) == 618 and np.isfinite(tr[FEATS + [TARGET]].to_numpy(dtype=float)).all())
    ref = DecisionTreeRegressor(max_depth=4, random_state=C.SEED).get_params()
    same = all({k: v for k, v in DecisionTreeRegressor(max_depth=d, random_state=C.SEED).get_params().items()
                if k != "max_depth"} == {k: v for k, v in ref.items() if k != "max_depth"} for d in DEPTHS)
    check("all grid trees share the Q3(b) tree settings except max_depth (seed 463)", same)

    fold_rows, preds = [], []
    folds = list(concrete_train_folds(mem))
    for d in DEPTHS:
        for k, fit_ids, cv_ids in folds:
            fit, cv = tr.loc[fit_ids], tr.loc[cv_ids]
            tree = DecisionTreeRegressor(max_depth=d, random_state=C.SEED).fit(fit[FEATS], fit[TARGET])
            p_fit, p_cv = tree.predict(fit[FEATS]), tree.predict(cv[FEATS])
            fold_rows.append({
                "max_depth": label(d), "fold": k, "n_fit": len(fit_ids), "n_cv_val": len(cv_ids),
                "fit_rmse": rmse(fit[TARGET], p_fit), "cv_val_rmse": rmse(cv[TARGET], p_cv),
                "realised_depth": int(tree.get_depth()), "n_leaves": int(tree.get_n_leaves()),
                "split_group_intersection": len(set(fit.split_group) & set(cv.split_group)),
                "row_intersection": len(set(fit_ids) & set(cv_ids)),
                "rows_all_train": bool(set(fit_ids) <= set(train_ids) and set(cv_ids) <= set(train_ids)),
                "n_features_in": int(tree.n_features_in_), "inputs_ok": list(tree.feature_names_in_) == FEATS})
            preds.append(pd.DataFrame({"max_depth": label(d), "row_id": cv_ids, "cv_fold": cv.cv_fold.to_numpy(),
                                       "split_group": cv.split_group.to_numpy(), "y_true_mpa": cv[TARGET].to_numpy(),
                                       "y_pred_mpa": p_cv}))
    fm = pd.DataFrame(fold_rows)
    fm["rmse_gap_cv_minus_fit"] = fm.cv_val_rmse - fm.fit_rmse
    oof = pd.concat(preds, ignore_index=True)

    # ---- fit-level checks ------------------------------------------------------------------------
    check("8 depths x 5 folds fitted; fit + CV-validation = 618 rows; fold sizes 129/124/115/115/135",
          len(fm) == 40 and ((fm.n_fit + fm.n_cv_val) == 618).all()
          and fm.groupby("fold").n_cv_val.first().tolist() == [129, 124, 115, 115, 135])
    check("every fit: split_group and row intersection fit vs CV-validation = 0, rows from train only",
          (fm.split_group_intersection == 0).all() and (fm.row_intersection == 0).all() and fm.rows_all_train.all())
    check("every tree uses exactly the 8 raw inputs", fm.inputs_ok.all() and (fm.n_features_in == 8).all())
    lim = fm[fm.max_depth != "unlimited"]
    check("realised depth <= max_depth for every limited tree",
          (lim.realised_depth <= lim.max_depth.astype(int)).all())

    # ---- OOF: write, read back, verify ------------------------------------------------------------
    oof.to_csv(out / "q3c_oof_predictions.csv", index=False)
    saved = pd.read_csv(out / "q3c_oof_predictions.csv", float_precision="round_trip", dtype={"max_depth": str})
    memi = mem.set_index("row_id")
    cov = all(len(s) == 618 and s.row_id.is_unique and set(s.row_id) == set(train_ids)
              and (s.cv_fold.to_numpy() == memi.loc[s.row_id, "cv_fold"].to_numpy()).all()
              and (s.split_group.to_numpy() == memi.loc[s.row_id, "split_group"].to_numpy()).all()
              for _, s in saved.groupby("max_depth"))
    check("OOF coverage 618/618 per depth; cv_fold and split_group match membership",
          cov and saved.max_depth.nunique() == len(DEPTHS))
    check("saved OOF predictions round-trip exactly", np.array_equal(saved.y_pred_mpa.to_numpy(), oof.y_pred_mpa.to_numpy()))
    re = (saved.assign(se=(saved.y_true_mpa - saved.y_pred_mpa) ** 2)
          .groupby(["max_depth", "cv_fold"]).se.mean().pow(0.5).rename("cv_rmse_re").reset_index()
          .rename(columns={"cv_fold": "fold"}))
    chk = fm.merge(re, on=["max_depth", "fold"], validate="one_to_one")
    dmax = float((chk.cv_val_rmse - chk.cv_rmse_re).abs().max())
    check("CV-validation RMSE recomputed from the saved OOF file == fold table", dmax <= 1e-9, f"max |diff|={dmax:.1e}")

    # ---- max_depth=4 == audited Q3(b) tree -----------------------------------------------------------
    qb = pd.read_csv(Q3B / "q3b_oof_predictions.csv", float_precision="round_trip").query("model == 'tree_d4'")
    s4 = saved[saved.max_depth == "4"].set_index("row_id").loc[qb.row_id]
    check("max_depth=4 OOF predictions == Q3(b) tree_d4 (618 rows, exact)",
          len(qb) == 618 and np.array_equal(s4.y_pred_mpa.to_numpy(), qb.y_pred_mpa.to_numpy())
          and np.array_equal(s4.cv_fold.to_numpy(), qb.cv_fold.to_numpy()),
          f"max |diff|={np.abs(s4.y_pred_mpa.to_numpy() - qb.y_pred_mpa.to_numpy()).max():.1e}")
    qbf = pd.read_csv(Q3B / "q3b_fold_metrics.csv", float_precision="round_trip").query("model == 'tree_d4'").set_index("fold")
    f4 = fm[fm.max_depth == "4"].set_index("fold")
    d4 = float((f4.cv_val_rmse - qbf.loc[f4.index, "rmse"]).abs().max())
    check("max_depth=4 fold CV RMSE == Q3(b) tree_d4 fold RMSE", d4 <= 1e-12, f"max |diff|={d4:.1e}")

    # ---- summary and selection --------------------------------------------------------------------
    srows = []
    for d in DEPTHS:
        f = fm[fm.max_depth == label(d)]
        srows.append({"max_depth": label(d), "grid_order": DEPTHS.index(d), "n_folds": len(f),
                      "fit_rmse_mean": f.fit_rmse.mean(), "fit_rmse_sd_sample": f.fit_rmse.std(ddof=1),
                      "cv_val_rmse_mean": f.cv_val_rmse.mean(), "cv_val_rmse_sd_sample": f.cv_val_rmse.std(ddof=1),
                      "cv_val_rmse_min": f.cv_val_rmse.min(), "cv_val_rmse_max": f.cv_val_rmse.max(),
                      "gap_mean": f.rmse_gap_cv_minus_fit.mean(),
                      "realised_depth_min": f.realised_depth.min(), "realised_depth_max": f.realised_depth.max(),
                      "n_leaves_mean": f.n_leaves.mean(), "n_leaves_min": f.n_leaves.min(), "n_leaves_max": f.n_leaves.max()})
    sm = pd.DataFrame(srows)
    best = sm.cv_val_rmse_mean.min()
    tied = sm[sm.cv_val_rmse_mean == best].sort_values("grid_order")    # grid is ordered shallow -> deep
    sel = tied.iloc[0]
    sm["rank_cv_val_rmse_mean"] = sm.cv_val_rmse_mean.rank(method="min").astype(int)
    sm["selected"] = sm.max_depth == sel.max_depth
    runner = sm[~sm.selected].sort_values(["cv_val_rmse_mean", "grid_order"]).iloc[0]
    re_sum = chk.groupby("max_depth").cv_rmse_re.agg(["mean", lambda x: x.std(ddof=1)])
    re_sum.columns = ["m", "s"]
    smi = sm.set_index("max_depth")
    check("summary mean and sample SD of CV RMSE recomputed from the saved OOF file",
          np.allclose(smi.loc[re_sum.index, "cv_val_rmse_mean"], re_sum.m, rtol=0, atol=1e-9)
          and np.allclose(smi.loc[re_sum.index, "cv_val_rmse_sd_sample"], re_sum.s, rtol=0, atol=1e-9))
    check("exactly one depth selected by lowest mean CV RMSE (tie -> shallower)",
          sm.selected.sum() == 1 and sel.cv_val_rmse_mean == sm.cv_val_rmse_mean.min(), f"selected={sel.max_depth}, tied={len(tied)}")
    selection = {"rule": "lowest unweighted mean CV-validation RMSE over the 5 saved folds; exact tie -> shallower depth",
                 "selected_max_depth": sel.max_depth, "cv_val_rmse_mean": sel.cv_val_rmse_mean,
                 "cv_val_rmse_sd_sample": sel.cv_val_rmse_sd_sample, "fit_rmse_mean": sel.fit_rmse_mean,
                 "n_candidates_at_minimum": int(len(tied)),
                 "runner_up_max_depth": runner.max_depth, "runner_up_cv_val_rmse_mean": runner.cv_val_rmse_mean,
                 "margin_to_runner_up": runner.cv_val_rmse_mean - sel.cv_val_rmse_mean,
                 "uses": "train CV only; separate validation and test partitions not used"}

    # ---- complexity plot ------------------------------------------------------------------------
    x = np.arange(len(DEPTHS))
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    for col, colour, lab in (("fit", "#4C72B0", "Fit rows of each fold (483–503 train rows)"),
                             ("cv_val", "#C44E52", "Held-out CV-validation fold (115–135 train rows)")):
        m, s = sm[f"{col}_rmse_mean"].to_numpy(), sm[f"{col}_rmse_sd_sample"].to_numpy()
        ax.plot(x, m, marker="o", color=colour, label=lab)
        ax.fill_between(x, m - s, m + s, color=colour, alpha=0.18, lw=0)
    xs = int(sel.grid_order)
    ax.axvline(xs, color="#555555", ls=":", lw=1.2)
    ax.annotate(f"selected: max_depth={sel.max_depth}\nCV RMSE {sel.cv_val_rmse_mean:.2f} MPa",
                xy=(xs, sel.cv_val_rmse_mean), xytext=(xs - 2.5, sm.cv_val_rmse_mean.max() + 0.6), fontsize=8.5,
                arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.8})
    ax.set_xticks(x, [label(d) if d is not None else "unlimited\n(None)" for d in DEPTHS])
    ax.set_xlabel("max_depth")
    ax.set_ylabel("RMSE (MPa)")
    ax.set_ylim(bottom=0)
    ax.set_title("Decision tree complexity curve: mean ± sample SD over 5 group folds", fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "q3c_complexity_curve.png", dpi=150, metadata={"Software": None})
    fig.savefig(out / "q3c_complexity_curve.pdf", metadata={"CreationDate": None, "Creator": None, "Producer": None})
    plt.close(fig)

    # ---- write ----------------------------------------------------------------------------------
    fm.to_csv(out / "q3c_fold_metrics.csv", index=False)
    sm.to_csv(out / "q3c_summary.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "q3c_checks.csv", index=False)
    n_fail = sum(not c["pass"] for c in checks)
    with open(out / "q3c_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    report = {
        "question": "Q3(c) decision-tree depth complexity curve (train CV only)",
        "grid": [label(d) for d in DEPTHS], "fixed": "DecisionTreeRegressor defaults, random_state=463, 8 raw inputs",
        "rows_used": "618 train rows in 5 saved group folds; validation and test not used",
        "summary": sm.to_dict("records"), "selection": selection, "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {C.SOURCES["concrete"]["zip_name"]: sha256_file(C.RAW_DIR / C.SOURCES["concrete"]["zip_name"]),
                          "concrete_splits.csv": sha256_file(C.SPLIT_DIR / "concrete_splits.csv"),
                          "q3b_oof_predictions.csv": sha256_file(Q3B / "q3b_oof_predictions.csv"),
                          "q3b_fold_metrics.csv": sha256_file(Q3B / "q3b_fold_metrics.csv")},
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__,
                        "pandas": pd.__version__, "sklearn": sklearn.__version__, "matplotlib": matplotlib.__version__},
    }
    with open(out / "q3c_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))

    pd.set_option("display.width", 220)
    print("\n", fm.drop(columns=["rows_all_train", "inputs_ok"]).round(4).to_string(index=False))
    print("\n", sm.round(4).to_string(index=False))
    print("\n", json.dumps(selection, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
