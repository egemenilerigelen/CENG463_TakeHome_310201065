"""Q3 concrete final evaluation of the five frozen regressors, with a synthetic rehearsal mode.

Both modes share one path: preflight -> exclusive output reservation -> data -> evaluate()
(model factory scripts/q3e_validation.make_model, one fit per candidate, one prediction pass,
CSV write at %.17g, round_trip read-back, metrics from the written file).

    --mode rehearsal   Fully synthetic three-way data (8 inputs + strength_mpa, disjoint mix groups).
                       Each candidate is fit once on synthetic train+val and scored on synthetic test.
                       The real workbook member is never opened; from the real membership file only
                       row_id, mix_group, split_group, split, cv_fold are selected, to confirm the
                       canonical 824 fit / 206 evaluation plan. Default output: outputs/q3_rehearsal/.
    --mode final       Requires --confirm-final-test, the approved freeze-manifest SHA-256, verified
                       source/archive/membership hashes, disjoint groups and an absent canonical
                       outputs/q3_final/. The directory is reserved (exclusive mkdir + reservation record)
                       before the workbook is opened. Fits on the 824 train+val rows, scores the 206 test
                       rows once. Not run in the rehearsal task.
    --verify DIR       Re-check a finished output directory from its files alone: output SHA-256s,
                       coverage, fit/evaluation disjointness, residual identity, metrics recomputed from
                       the written predictions.

Selected model (fixed before any test data): the depth-12 tree, lowest saved train GroupKFold RMSE.
MAE and RMSE are in MPa, R^2 is unitless; residual = true - prediction.

Exit status: 0 passed, 1 evaluation/verification failed (reservation and partial records kept),
2 preflight refused (nothing created).
"""

import argparse
import datetime as dt
import hashlib
import io
import json
import platform
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))

MANIFEST_REL = "outputs/q3/q3_frozen_manifest.json"
MANIFEST_SHA = "a3ad5dc2325e183f4e3a49abdf484edadb0bb888de1dc786e943d86c84eb6089"
FINAL_REL = "outputs/q3_final"
META = ["row_id", "mix_group", "split_group", "split", "cv_fold"]
MODELS = ["dummy_mean", "ols", "ridge", "lasso", "tree"]
LINEAR = {"ols", "ridge", "lasso"}
PRED_COLS = ["mode", "synthetic", "model", "row_id", "y_true_mpa", "y_pred_mpa", "residual_mpa"]
METRICS = ["mae_mpa", "rmse_mpa", "r2"]
SYNTHETIC_SIZES = {"train": 108, "val": 36, "test": 36}
SYNTHETIC_SEED = 20261204
HASHED_OUTPUTS = ["q3_reservation.json", "q3_fit_membership.csv", "q3_predictions.csv", "q3_metrics.csv",
                  "q3_fit_log.csv", "q3_warnings.csv"]
SYNTHETIC_INPUTS = ["q3_synthetic_data.csv", "q3_synthetic_membership.csv"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def ids_sha(ids):
    return sha(",".join(str(int(i)) for i in sorted(ids)).encode())


def checked_bytes(path, expected):
    contents = Path(path).read_bytes()
    if sha(contents) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return contents


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def partition(data, sizes):
    """Fit (train+val) and evaluation (test) rows after group/fold disjointness checks on metadata only."""
    if list(data.columns[:5]) != META or data[META].isna().any().any() or not data.row_id.is_unique:
        raise ValueError("membership requires the five metadata columns, complete values and unique row IDs")
    if data.split.value_counts().to_dict() != sizes:
        raise ValueError("membership split sizes do not match the plan")
    for col in ("mix_group", "split_group"):
        if not data.groupby(col).split.nunique().eq(1).all():
            raise ValueError(f"{col} crosses a split boundary")
    if not data.groupby("mix_group").split_group.nunique().eq(1).all():
        raise ValueError("an exact mix_group spans multiple split_groups")
    train = data[data.split == "train"]
    if not train.groupby("split_group").cv_fold.nunique().eq(1).all():
        raise ValueError("a training split_group crosses a fold boundary")
    if set(train.cv_fold) != set(range(5)) or not data[data.split != "train"].cv_fold.eq(-1).all():
        raise ValueError("unexpected CV fold codes")
    fit = data[data.split.isin(["train", "val"])].sort_values("row_id")
    evaluate = data[data.split == "test"].sort_values("row_id")
    for col in ("row_id", "mix_group", "split_group"):
        if not set(fit[col]).isdisjoint(evaluate[col]):
            raise ValueError(f"fit and evaluation rows share {col}")
    return fit, evaluate


def preflight(mode, confirm, out_dir=None, root=ROOT, manifest_sha=MANIFEST_SHA):
    """Guard checks, frozen hashes and the canonical 824/206 plan from membership metadata only.

    Reads bytes (for SHA-256) of the freeze manifest, its decision sources, the raw archive and the
    membership file; parses only the five metadata columns of the membership. Creates nothing.
    """
    root = Path(root).resolve()
    final_dir = root / FINAL_REL
    if mode not in ("rehearsal", "final"):
        raise ValueError(f"unknown mode {mode!r}")
    if mode == "final" and not confirm:
        raise ValueError("final mode requires --confirm-final-test")
    if mode == "rehearsal" and confirm:
        raise ValueError("--confirm-final-test is only for final mode")
    frozen = json.loads(checked_bytes(root / MANIFEST_REL, manifest_sha))
    if not frozen.get("frozen_before_test"):
        raise ValueError("freeze manifest is not marked frozen_before_test")
    plan = frozen["evaluation"][mode]
    dest = Path(out_dir).resolve() if out_dir else root / plan["output_dir"]
    if mode == "final" and dest != final_dir:
        raise ValueError(f"final mode writes only to {final_dir}")
    if mode == "rehearsal" and (dest == final_dir or final_dir in dest.parents):
        raise ValueError("rehearsal cannot use the final directory")
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"output directory already exists: {dest}")

    for name, expected in frozen["decision_sources_sha256"].items():
        checked_bytes(root / name, expected)
    raw = frozen["raw_archive"]
    checked_bytes(root / raw["path"], raw["sha256"])
    mem = frozen["membership"]
    if mem["metadata_columns"] != META:
        raise ValueError("freeze manifest metadata columns differ from the allowed five")
    contents = checked_bytes(root / mem["path"], mem["sha256"])
    membership = pd.read_csv(io.BytesIO(contents), usecols=META)[META]
    if sorted(membership.row_id) != list(range(len(membership))):
        raise ValueError("membership row IDs must match the workbook row positions")
    fit, evaluate = partition(membership, mem["split_sizes"])
    fold_sizes = membership[membership.split == "train"].cv_fold.value_counts().sort_index()
    final = frozen["evaluation"]["final"]
    if final["fit_splits"] != ["train", "val"] or final["evaluation_split"] != "test":
        raise ValueError("final plan splits differ from train+val -> test")
    if not (len(fit), len(evaluate)) == (final["fit_rows"], final["evaluation_rows"]) == (824, 206):
        raise ValueError("incorrect final fit or evaluation membership")
    if {str(k): int(v) for k, v in fold_sizes.items()} != mem["train_fold_sizes"]:
        raise ValueError("training fold sizes differ from the freeze manifest")
    final_plan = {"fit_ids": len(fit), "evaluation_ids": len(evaluate),
                  "fit_ids_sha256": ids_sha(fit.row_id), "evaluation_ids_sha256": ids_sha(evaluate.row_id),
                  "real_membership_fields_read": META}
    return {"root": root, "final_dir": final_dir, "frozen": frozen, "membership": membership,
            "dest": dest, "final_plan": final_plan, "manifest_sha256": manifest_sha}


def reserve_output(dest, mode, script_sha, manifest_sha):
    """Exclusive mkdir plus a reservation record; must precede any opening of the real workbook."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.mkdir(exist_ok=False)
    write_json(dest / "q3_reservation.json", {
        "mode": mode, "synthetic": mode == "rehearsal",
        "reserved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "freeze_manifest_sha256": manifest_sha, "script_sha256": script_sha,
        "real_workbook_opened_before_reservation": False,
    })


def synthetic_data(features, target, seed=SYNTHETIC_SEED):
    """Generated concrete-like rows: 60 mixes x 3 ages, mixes assigned whole to train/val/test."""
    rng = np.random.default_rng(seed)
    n_mix = 60
    blend = np.column_stack((rng.uniform(140, 520, n_mix), rng.uniform(0, 250, n_mix) * (rng.random(n_mix) < 0.6),
                             rng.uniform(0, 180, n_mix) * (rng.random(n_mix) < 0.5), rng.uniform(140, 225, n_mix),
                             rng.uniform(0, 25, n_mix) * (rng.random(n_mix) < 0.7), rng.uniform(800, 1120, n_mix),
                             rng.uniform(600, 950, n_mix)))
    group = np.repeat(np.arange(n_mix), 3)
    age = np.tile([7, 28, 90], n_mix).astype(float)
    values = np.column_stack((blend[group], age))
    data = pd.DataFrame(values, columns=features)
    binder = data.cement + 0.7 * data.slag + 0.4 * data.fly_ash
    data[target] = (55 * np.tanh(binder / data.water / 3.0) * np.log1p(age) / np.log1p(90)
                    + 0.3 * data.superplasticizer + rng.normal(0, 2.0, len(age)))
    order = rng.permutation(n_mix)
    split_of = np.empty(n_mix, dtype=object)
    split_of[order[:36]], split_of[order[36:48]], split_of[order[48:]] = "train", "val", "test"
    fold_of = np.full(n_mix, -1)
    fold_of[order[:36]] = np.arange(36) % 5
    data.insert(0, "row_id", 100000 + np.arange(len(data)))
    members = pd.DataFrame({"row_id": data.row_id, "mix_group": 9000 + group, "split_group": 9000 + group,
                            "split": split_of[group], "cv_fold": fold_of[group]})
    return data, members


def load_final_data(frozen, root=ROOT):
    """The only real-data path. The caller must have reserved the final directory first."""
    from ceng463 import config

    raw = frozen["raw_archive"]
    contents = checked_bytes(Path(root) / raw["path"], raw["sha256"])
    with zipfile.ZipFile(io.BytesIO(contents)) as archive:
        workbook = archive.read(raw["member"])
    frame = pd.read_excel(io.BytesIO(workbook), engine="xlrd")
    expected = frozen["feature_columns"] + [frozen["target"]["column"]]
    if expected != config.CONCRETE_COLS or len(frame.columns) != len(expected):
        raise ValueError("workbook schema does not match the frozen concrete columns")
    frame.columns = expected
    frame.insert(0, "row_id", np.arange(len(frame)))
    return frame


def fit_predict(estimator, fit_x, fit_y, eval_x):
    """One fit and one prediction pass; warnings recorded separately per phase."""
    notes = []
    for phase, call, args in (("fit", estimator.fit, (fit_x, fit_y)), ("predict", estimator.predict, (eval_x,))):
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            result = call(*args)
        notes.extend({"phase": phase, "category": w.category.__name__, "message": str(w.message)} for w in captured)
    return result, notes


def read_predictions(path):
    return pd.read_csv(path, float_precision="round_trip")


def score(frame):
    """MAE/RMSE (MPa) and R^2 per model from a prediction table, in MODELS order."""
    rows = []
    for model in MODELS:
        group = frame[frame.model == model]
        y, p = group.y_true_mpa.to_numpy(), group.y_pred_mpa.to_numpy()
        rows.append({"model": model, "n_evaluate": len(group), "mae_mpa": mean_absolute_error(y, p),
                     "rmse_mpa": root_mean_squared_error(y, p), "r2": r2_score(y, p)})
    return pd.DataFrame(rows)


def numpy_score(y, p):
    resid = y - p
    return (np.mean(np.abs(resid)), np.sqrt(np.mean(resid ** 2)),
            1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2))


def frozen_settings_agree(frozen):
    """The manifest's candidate settings and CV RMSEs equal those read by Q3(e) from the Q3(b-d) outputs."""
    from q3e_validation import frozen_settings

    table = frozen_settings()[0].set_index("model")
    for c in frozen["candidates"]:
        row = table.loc[c["model"]]
        params = c["parameters"]
        if (row.cv_rmse_mean != c["cv_rmse_mean_mpa"] or row.cv_rmse_sd_sample != c["cv_rmse_sample_sd_mpa"]
                or int(row.cv_rank) != c["cv_rank"]):
            return False
        if "alpha" in params and float(row.alpha) != params["alpha"]:
            return False
        if "max_depth" in params and int(row.max_depth) != params["max_depth"]:
            return False
    return True


def evaluate(frozen, frame, members, mode, dest, checks, sizes):
    """Shared model-building, fit, prediction, write, read-back and scoring path for both modes."""
    from q3e_validation import LASSO_MAX_ITER, LASSO_TOL, make_model

    def record(name, passed, detail=""):
        checks.append({"check": name, "pass": bool(passed), "detail": str(detail)})
        if not passed:
            raise ValueError(f"check failed: {name}")

    features = frozen["feature_columns"]
    target = frozen["target"]["column"]
    synthetic = mode == "rehearsal"
    candidates = frozen["candidates"]
    selected = frozen["selected_model"]
    record("five frozen regressors in order; train-CV leader is the selected depth-12 tree",
           [c["model"] for c in candidates] == MODELS
           and selected == min(candidates, key=lambda c: c["cv_rmse_mean_mpa"])["model"] == "tree"
           and candidates[-1]["parameters"] == {"max_depth": 12, "random_state": frozen["model_seed"]})
    record("manifest settings and CV RMSEs equal the hash-verified Q3(b-d) selection outputs",
           frozen_settings_agree(frozen))
    record("Lasso solver settings in the factory equal the manifest",
           {"max_iter": LASSO_MAX_ITER, "tol": LASSO_TOL}
           == {k: candidates[3]["parameters"][k] for k in ("max_iter", "tol")})
    fit, evaluation = partition(members, sizes)
    record("fit/evaluation row IDs, mix_groups and split_groups disjoint; sizes as planned",
           len(fit) == sizes["train"] + sizes["val"] and len(evaluation) == sizes["test"],
           f"fit={len(fit)} evaluate={len(evaluation)}")
    index = frame.set_index("row_id", verify_integrity=True)
    record("input row IDs equal membership IDs; eight inputs plus target, all finite",
           set(index.index) == set(members.row_id) and len(features) == 8
           and list(index.columns) == features + [target]
           and np.isfinite(index[features + [target]].to_numpy(dtype=float)).all())
    fit_x, eval_x = (index.loc[m.row_id.to_numpy(), features] for m in (fit, evaluation))
    fit_y, eval_y = (index.loc[m.row_id.to_numpy(), target].to_numpy(dtype=float) for m in (fit, evaluation))
    record("evaluation target varies (R^2 defined)", len(eval_y) > 1 and np.ptp(eval_y) > 0,
           f"sd={eval_y.std(ddof=1):.4f} MPa")
    membership = pd.concat([fit.assign(role="fit"), evaluation.assign(role="evaluate")], ignore_index=True)
    membership.assign(mode=mode, synthetic=synthetic).to_csv(dest / "q3_fit_membership.csv", index=False)

    settings = pd.DataFrame([{"model": c["model"], "alpha": c["parameters"].get("alpha"),
                              "max_depth": c["parameters"].get("max_depth")} for c in candidates])
    results, fit_log, warning_log = [], [], []
    for candidate in candidates:
        model = candidate["model"]
        estimator = make_model(model, settings)
        core = estimator.named_steps["model"] if model in LINEAR else estimator
        params = core.get_params()
        record(f"{model}: built estimator matches the frozen class and parameters",
               type(core).__name__ == candidate["estimator"]
               and all(params[k] == v for k, v in candidate["parameters"].items()))
        predicted, notes = fit_predict(estimator, fit_x, fit_y, eval_x)
        record(f"{model}: one finite prediction per evaluation row",
               predicted.shape == eval_y.shape and np.isfinite(predicted).all())
        log = {"mode": mode, "synthetic": synthetic, "model": model, "fit_calls": 1, "predict_calls": 1,
               "n_fit": len(fit_x), "n_evaluate": len(eval_x), "preprocessing": candidate["preprocessing"],
               "scaler_n_samples_seen": "", "n_fit_warnings": sum(n["phase"] == "fit" for n in notes),
               "n_predict_warnings": sum(n["phase"] == "predict" for n in notes)}
        if model in LINEAR:
            scaler = estimator.named_steps["scale"].named_transformers_["scale"]
            record(f"{model}: scaler learned from the fit rows only (count, mean, variance)",
                   int(scaler.n_samples_seen_) == len(fit_x)
                   and np.allclose(scaler.mean_, fit_x.mean(), rtol=0, atol=1e-10)
                   and np.allclose(scaler.var_, fit_x.var(ddof=0), rtol=0, atol=1e-10)
                   and list(scaler.feature_names_in_) == features)
            log["scaler_n_samples_seen"] = int(scaler.n_samples_seen_)
        results.append(pd.DataFrame({"mode": mode, "synthetic": synthetic, "model": model,
                                     "row_id": evaluation.row_id.to_numpy(), "y_true_mpa": eval_y,
                                     "y_pred_mpa": predicted, "residual_mpa": eval_y - predicted}))
        fit_log.append(log)
        warning_log.extend({"mode": mode, "synthetic": synthetic, "model": model, **n} for n in notes)

    original = pd.concat(results, ignore_index=True)[PRED_COLS]
    fmt = frozen["evaluation"]["prediction_csv"]
    record("prediction CSV contract is %.17g / round_trip",
           fmt == {"float_format": "%.17g", "read_float_precision": "round_trip"})
    path = dest / "q3_predictions.csv"
    original.to_csv(path, index=False, float_format=fmt["float_format"])
    saved = read_predictions(path)
    record("written predictions read back (round_trip) identical to memory",
           list(saved.columns) == PRED_COLS and saved.equals(original))
    eval_ids = set(evaluation.row_id)
    record("each of the five candidates covers the same evaluation IDs exactly once",
           all(len(g) == len(eval_ids) and set(g.row_id) == eval_ids and g.row_id.is_unique
               for _, g in saved.groupby("model")) and sorted(saved.model.unique()) == sorted(MODELS))
    scores = score(saved)
    memory = score(original)
    record("metrics recomputed from the written file equal the in-memory metrics",
           scores[METRICS].equals(memory[METRICS]))
    record("MAE/RMSE/R^2 finite for every candidate", np.isfinite(scores[METRICS].to_numpy()).all())
    scores.insert(0, "synthetic", synthetic)
    scores.insert(0, "mode", mode)
    scores.insert(3, "selected_before_test", scores.model == selected)
    scores.insert(4, "cv_rank", [c["cv_rank"] for c in candidates])
    scores.to_csv(dest / "q3_metrics.csv", index=False, float_format="%.17g")
    pd.DataFrame(fit_log).to_csv(dest / "q3_fit_log.csv", index=False)
    pd.DataFrame(warning_log, columns=["mode", "synthetic", "model", "phase", "category", "message"]).to_csv(
        dest / "q3_warnings.csv", index=False)
    return {"n_fit": len(fit), "n_evaluate": len(evaluation), "n_predictions": len(saved),
            "fit_ids_sha256": ids_sha(fit.row_id), "evaluation_ids_sha256": ids_sha(evaluation.row_id),
            "n_warnings": len(warning_log)}


def verify_outputs(dest):
    """Re-check a finished output directory from its files alone. Returns a list of check dicts."""
    dest = Path(dest)
    out = []

    def check(name, passed, detail=""):
        out.append({"check": name, "pass": bool(passed), "detail": str(detail)})

    run = json.loads((dest / "q3_run_manifest.json").read_text(encoding="utf-8"))
    check("run manifest status passed", run.get("status") == "passed")
    hashes = run.get("output_sha256", {})
    for name in HASHED_OUTPUTS + (SYNTHETIC_INPUTS if run.get("synthetic") else []):
        check(f"{name} SHA-256 equals the run manifest", (dest / name).exists()
              and sha((dest / name).read_bytes()) == hashes.get(name))
    preds = read_predictions(dest / "q3_predictions.csv")
    members = pd.read_csv(dest / "q3_fit_membership.csv")
    metrics = pd.read_csv(dest / "q3_metrics.csv", float_precision="round_trip")
    check("mode/synthetic labels consistent across outputs",
           set(preds["mode"]) == set(members["mode"]) == set(metrics["mode"]) == {run["mode"]}
           and set(preds.synthetic) == set(members.synthetic) == set(metrics.synthetic) == {run["synthetic"]})
    fit, ev = members[members.role == "fit"], members[members.role == "evaluate"]
    check("fit and evaluation share no row_id, mix_group or split_group",
           all(set(fit[c]).isdisjoint(ev[c]) for c in ("row_id", "mix_group", "split_group")))
    eval_ids = set(ev.row_id)
    check("five candidates, each covering the same evaluation IDs exactly once",
           sorted(preds.model.unique()) == sorted(MODELS)
           and all(len(g) == len(eval_ids) and set(g.row_id) == eval_ids and g.row_id.is_unique
                   for _, g in preds.groupby("model")), f"{len(eval_ids)} IDs")
    check("y_true identical across candidates for each row",
           preds.groupby("row_id").y_true_mpa.nunique().eq(1).all())
    check("residual_mpa == y_true_mpa - y_pred_mpa exactly",
           np.array_equal(preds.residual_mpa.to_numpy(), (preds.y_true_mpa - preds.y_pred_mpa).to_numpy()))
    recomputed = score(preds).set_index("model")
    stored = metrics.set_index("model")
    check("sklearn metrics from the written predictions equal q3_metrics.csv",
           np.array_equal(recomputed.loc[MODELS, METRICS].to_numpy(), stored.loc[MODELS, METRICS].to_numpy()))
    ok = True
    for model, g in preds.groupby("model"):
        ok &= np.allclose(numpy_score(g.y_true_mpa.to_numpy(), g.y_pred_mpa.to_numpy()),
                          stored.loc[model, METRICS].to_numpy(dtype=float), rtol=1e-12, atol=1e-12)
    check("independent numpy MAE/RMSE/R^2 agree with q3_metrics.csv (1e-12)", ok)
    check("selected model is the frozen depth-12 tree",
           stored.index[stored.selected_before_test].tolist() == ["tree"] == [run["selected_model"]])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["rehearsal", "final"])
    parser.add_argument("--out-dir", type=Path, help="rehearsal only (final always uses outputs/q3_final)")
    parser.add_argument("--confirm-final-test", action="store_true")
    parser.add_argument("--verify", type=Path, metavar="DIR", help="re-check a finished output directory")
    args = parser.parse_args(argv)
    if args.verify:
        rows = verify_outputs(args.verify)
        for row in rows:
            print(f"[{'PASS' if row['pass'] else 'FAIL'}] {row['check']} {row['detail']}")
        failed = sum(not r["pass"] for r in rows)
        print(f"verify: {len(rows) - failed}/{len(rows)} checks passed, {args.verify}")
        return int(failed > 0)
    if not args.mode:
        parser.error("--mode or --verify is required")
    try:
        pre = preflight(args.mode, args.confirm_final_test, args.out_dir)
        script_sha = sha(Path(__file__).read_bytes())
        reserve_output(pre["dest"], args.mode, script_sha, pre["manifest_sha256"])
    except (OSError, ValueError, KeyError) as exc:
        print(f"Preflight refused: {exc}", file=sys.stderr)
        return 2
    return run(pre, args.mode, script_sha, ["scripts/q3_final.py", *(argv if argv is not None else sys.argv[1:])])


def run(pre, mode, script_sha, command):
    """Everything after the reservation. Failures keep the reservation and partial records."""
    frozen, dest, root = pre["frozen"], pre["dest"], pre["root"]
    synthetic = mode == "rehearsal"
    manifest = {
        "mode": mode, "synthetic": synthetic, "status": "failed",
        "data_scope": ("fully synthetic generated rows; real workbook member not opened" if synthetic
                       else "real concrete workbook: fit train+val, evaluate test once"),
        "command": [Path(sys.executable).name, *command],
        "freeze_manifest_path": MANIFEST_REL, "freeze_manifest_sha256": pre["manifest_sha256"],
        "script_sha256": script_sha, "selected_model": frozen["selected_model"],
        "selection_rule": frozen["selection_rule"],
        "source_hashes_verified": sorted(frozen["decision_sources_sha256"])
                                  + [frozen["raw_archive"]["path"], frozen["membership"]["path"]],
        "real_workbook_load_started": False,
        "canonical_final_plan_from_metadata": pre["final_plan"],
        "units": frozen["evaluation"]["metrics"], "residual_definition": "y_true_mpa - y_pred_mpa",
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    checks = [{"check": "preflight: freeze/source/archive/membership hashes, metadata-only 824/206 plan",
               "pass": True, "detail": f"fit={pre['final_plan']['fit_ids']} eval={pre['final_plan']['evaluation_ids']}"}]
    try:
        if synthetic:
            frame, members = synthetic_data(frozen["feature_columns"], frozen["target"]["column"])
            frame.to_csv(dest / "q3_synthetic_data.csv", index=False, float_format="%.17g")
            members.to_csv(dest / "q3_synthetic_membership.csv", index=False)
            sizes = SYNTHETIC_SIZES
            manifest["synthetic_seed"] = SYNTHETIC_SEED
        else:
            manifest["real_workbook_load_started"] = True
            write_json(dest / "q3_run_manifest.json", manifest)  # trace kept even if loading fails
            frame = load_final_data(frozen, root)
            members = pre["membership"]
            sizes = frozen["membership"]["split_sizes"]
        manifest.update(evaluate(frozen, frame, members, mode, dest, checks, sizes))
        manifest["status"] = "passed"
    except Exception as exc:  # keep the reservation and whatever was written
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        if checks[-1]["pass"]:
            checks.append({"check": manifest["error"], "pass": False, "detail": ""})
        print(f"Evaluation stopped: {exc}", file=sys.stderr)
    names = HASHED_OUTPUTS + (SYNTHETIC_INPUTS if synthetic else [])
    manifest["output_sha256"] = {n: sha((dest / n).read_bytes()) for n in names if (dest / n).exists()}
    pd.DataFrame(checks).to_csv(dest / "q3_checks.csv", index=False)
    manifest["n_checks"] = len(checks)
    manifest["n_failed"] = sum(not row["pass"] for row in checks)
    write_json(dest / "q3_run_manifest.json", manifest)
    print(f"{mode}: {manifest['status']} ({manifest['n_checks'] - manifest['n_failed']}/{manifest['n_checks']} checks), {dest}")
    return int(manifest["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
