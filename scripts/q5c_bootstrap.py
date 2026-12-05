"""Q5(c) paired bootstrap CI for the clean-validation Macro-F1 difference LR - GB (task 23).

Pair (fixed before resampling by the Q5(a) training-CV Macro-F1 rule): the best Q2 candidate
Logistic Regression (lr_C0.1_cwbalanced) and the best ensemble Gradient Boosting (gb_n200_lr0.1).

Data. Only saved outputs are read: the Q5(a) candidate manifest and CV summary, the Q4(e)
frozen-settings record, the Q4(e) clean validation predictions and scores, the Q5(b) level-0
scores, and row_id/split/cv_fold of the membership file (only the text before the third comma;
the Target field is not parsed). No raw data, no refit, no test inputs or labels.

Method. The two models' 885 validation rows are paired by row_id and sorted by row_id. With
numpy.random.default_rng(463), B = 5,000 replicates each draw 885 student indices with
replacement (rng.integers(0, 885, size=885)); the same indices are applied to y_true and to
both models' predictions. Per replicate: Macro-F1 of each model (labels = Dropout, Enrolled,
Graduate; zero_division=0) and the difference LR - GB. Reported: observed scores and difference,
bootstrap mean / SD of the difference, and the 95 % percentile interval (2.5 % and 97.5 %
percentiles of the 5,000 differences, numpy linear interpolation). Sampling unit: student.

The interval describes the frozen models' score difference on this validation sample only; it
does not cover the variability from re-running training or the hyperparameter search.

Checks: candidate ids == Q5(a) manifest == Q4(e) frozen record; pair == Q5(a) CV rule; each
model has 885 unique row_ids that are exactly the validation membership (zero overlap with
train/test); both models cover the same row_ids with identical y_true; labels within the class
order; observed Macro-F1 == Q4(e) validation scores and Q5(b) level-0 scores (1e-12). A
membership or label mismatch prints the candidate(s) and source file and exits 1.

Usage: python scripts/q5c_bootstrap.py [--out-dir DIR] [--source-dir DIR]
       defaults: --out-dir outputs/q5c, --source-dir outputs (override only for negative checks)
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ceng463 import config as C  # noqa: E402  (constants only)

CLASSES = list(C.CLASS_ORDER)
PAIR = {"lr": ("logreg", "lr_C0.1_cwbalanced"), "gb": ("gradient_boosting", "gb_n200_lr0.1")}
PAIR_TAG = "lr_C0.1_cwbalanced|gb_n200_lr0.1"
B, N_VAL, TOL = 5000, 885, 1e-12
DEFAULT_OUT = C.OUT_DIR / "q5c"
SRC = C.OUT_DIR
REL = {"q5a_manifest": "q5a/q5a_candidate_manifest.json", "q5a_summary": "q5a/q5a_cv_summary.csv",
       "q4e_frozen": "q4e/q4e_frozen_settings.csv", "q4e_pred": "q4e/q4e_validation_predictions.csv",
       "q4e_scores": "q4e/q4e_validation_scores.csv", "q5b_scores": "q5b/q5b_scores.csv",
       "splits": "splits/student_splits.csv"}

checks = []


class CheckFailed(Exception):
    pass


def check(name, ok, detail="", candidate="", source=""):
    checks.append({"candidate_id": candidate, "check": name, "pass": bool(ok), "source": source,
                   "detail": str(detail)})
    tag = f" [{candidate} | {source}]" if candidate or source else ""
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{tag} {detail}")
    if not ok:
        raise CheckFailed(f"{name}: candidate={candidate or '-'} source={source or '-'} {detail}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def src(key):
    return SRC / REL[key]


def read_membership():
    """row_id/split for every row; only the text before the third comma is split."""
    rows = []
    with open(src("splits"), newline="") as f:
        header = f.readline().rstrip("\r\n")
        check("membership: header", header == "row_id,split,cv_fold,Target", header, "membership",
              rel(src("splits")))
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                rid, split, _fold, _rest = line.split(",", 3)
                rows.append((int(rid), split))
    mem = pd.DataFrame(rows, columns=["row_id", "split"])
    check("membership: row_id unique", mem.row_id.is_unique, int(mem.row_id.duplicated().sum()), "membership",
          rel(src("splits")))
    return mem


def macro_f1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT), help="output directory (default outputs/q5c)")
    ap.add_argument("--source-dir", default=str(C.OUT_DIR), help="root of q5a/, q4e/, q5b/, splits/ (default outputs)")
    args = ap.parse_args()
    global SRC
    SRC = Path(args.source_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    try:
        run(out_dir, args)
    except CheckFailed as e:
        print(f"\nSTOP: {e}", file=sys.stderr)
        status = 1
    pd.DataFrame(checks).to_csv(out_dir / "q5c_checks.csv", index=False)
    if status:
        print(f"wrote {out_dir / 'q5c_checks.csv'} (failed run; no results written)")
    return status


def run(out_dir, args):
    # ---- candidate ids and pair rule ----------------------------------------------------------------------
    man = json.loads(src("q5a_manifest").read_text())
    man_ids = {c["model"]: c["candidate_id"] for c in man["candidates"]}
    frozen = pd.read_csv(src("q4e_frozen")).set_index("model").candidate_id
    for k, (model, cid) in PAIR.items():
        check("candidate id == Q5(a) manifest", man_ids.get(model) == cid, man_ids.get(model), cid,
              rel(src("q5a_manifest")))
        check("candidate id == Q4(e) frozen-settings record", frozen.get(model) == cid, frozen.get(model), cid,
              rel(src("q4e_frozen")))
    summ = pd.read_csv(src("q5a_summary"))
    q2 = summ[summ.model.isin(["logreg", "gnb", "knn"])].sort_values("macro_f1_mean", ascending=False)
    ens = summ[summ.model.isin(["random_forest", "adaboost", "gradient_boosting"])].sort_values(
        "macro_f1_mean", ascending=False)
    check("pair rule: best Q2 candidate and best ensemble by Q5(a) training-CV Macro-F1",
          q2.candidate_id.iloc[0] == PAIR["lr"][1] and ens.candidate_id.iloc[0] == PAIR["gb"][1],
          f"Q2 best={q2.candidate_id.iloc[0]} ensemble best={ens.candidate_id.iloc[0]}", PAIR_TAG,
          rel(src("q5a_summary")))

    # ---- membership and predictions -----------------------------------------------------------------------
    mem = read_membership()
    val_ids = set(mem.row_id[mem.split == "val"])
    other_ids = set(mem.row_id[mem.split != "val"])
    check("membership: 885 validation row_ids", len(val_ids) == N_VAL, len(val_ids), "membership",
          rel(src("splits")))
    pred = pd.read_csv(src("q4e_pred"))
    need = {"model", "row_id", "y_true", "y_pred"}
    check("predictions: required columns", need <= set(pred.columns), sorted(need - set(pred.columns)), PAIR_TAG,
          rel(src("q4e_pred")))
    per = {}
    for k, (model, cid) in PAIR.items():
        s = pred[pred.model == model]
        ids = set(s.row_id)
        ps = rel(src("q4e_pred"))
        check("predictions: 885 rows, row_id unique", len(s) == N_VAL and s.row_id.is_unique,
              f"rows={len(s)} unique={s.row_id.nunique()}", cid, ps)
        check("predictions: row_ids == validation membership, zero overlap with train/test",
              ids == val_ids and not ids & other_ids,
              f"missing={len(val_ids - ids)} extra={len(ids - val_ids)} train/test={len(ids & other_ids)}", cid, ps)
        check("predictions: y_true and y_pred inside class order",
              set(s.y_true) <= set(CLASSES) and set(s.y_pred) <= set(CLASSES),
              sorted(set(s.y_true) | set(s.y_pred)), cid, ps)
        per[k] = s.sort_values("row_id").reset_index(drop=True)
    lr, gb = per["lr"], per["gb"]
    check("pair: same 885 row_ids in the same sorted order",
          np.array_equal(lr.row_id.to_numpy(), gb.row_id.to_numpy()),
          f"symmetric difference={len(set(lr.row_id) ^ set(gb.row_id))}", PAIR_TAG, rel(src("q4e_pred")))
    n_lab = int((lr.y_true.to_numpy() != gb.y_true.to_numpy()).sum())
    check("pair: y_true identical row by row", n_lab == 0, f"mismatches={n_lab}", PAIR_TAG, rel(src("q4e_pred")))

    paired = pd.DataFrame({"row_id": lr.row_id, "y_true": lr.y_true, "y_pred_lr": lr.y_pred,
                           "y_pred_gb": gb.y_pred})
    paired["correct_lr"] = paired.y_pred_lr == paired.y_true
    paired["correct_gb"] = paired.y_pred_gb == paired.y_true
    y = paired.y_true.to_numpy()
    p_lr, p_gb = paired.y_pred_lr.to_numpy(), paired.y_pred_gb.to_numpy()

    # ---- observed scores, tied to Q4(e) and Q5(b) level 0 ----------------------------------------------
    obs_lr, obs_gb = macro_f1(y, p_lr), macro_f1(y, p_gb)
    q4e = pd.read_csv(src("q4e_scores")).set_index("candidate_id").val_macro_f1
    q5b = pd.read_csv(src("q5b_scores"))
    q5b = q5b[q5b.level_pct == 0].set_index("candidate_id").macro_f1
    for k, obs in (("lr", obs_lr), ("gb", obs_gb)):
        cid = PAIR[k][1]
        d4, d5 = abs(obs - q4e[cid]), abs(obs - q5b[cid])
        check("observed Macro-F1 == Q4(e) validation score", d4 <= TOL, f"|d|={d4:.1e}", cid, rel(src("q4e_scores")))
        check("observed Macro-F1 == Q5(b) level-0 score", d5 <= TOL, f"|d|={d5:.1e}", cid, rel(src("q5b_scores")))
    obs_diff = obs_lr - obs_gb

    # ---- paired bootstrap ---------------------------------------------------------------------------------
    rng = np.random.default_rng(C.SEED)
    idx_hash = hashlib.sha256()
    reps = np.empty((B, 3))
    for b in range(B):
        idx = rng.integers(0, N_VAL, size=N_VAL)
        idx_hash.update(idx.astype(np.int64).tobytes())
        f_lr, f_gb = macro_f1(y[idx], p_lr[idx]), macro_f1(y[idx], p_gb[idx])
        reps[b] = (f_lr, f_gb, f_lr - f_gb)
    boot = pd.DataFrame({"replicate": np.arange(B), "macro_f1_lr": reps[:, 0], "macro_f1_gb": reps[:, 1],
                         "diff_lr_minus_gb": reps[:, 2]})
    check("bootstrap: 5,000 finite replicates", len(boot) == B and np.isfinite(reps).all(), len(boot), PAIR_TAG)
    lo, hi = np.percentile(boot.diff_lr_minus_gb, [2.5, 97.5])
    ci_lr = np.percentile(boot.macro_f1_lr, [2.5, 97.5])
    ci_gb = np.percentile(boot.macro_f1_gb, [2.5, 97.5])
    disc = pd.crosstab(paired.correct_lr, paired.correct_gb)

    summary = {
        "pair": {"model_a": PAIR["lr"][1], "model_b": PAIR["gb"][1], "difference": "Macro-F1(LR) - Macro-F1(GB)",
                 "rule": "best Q2 candidate and best ensemble by Q5(a) training-CV Macro-F1, fixed before resampling"},
        "n_validation": N_VAL, "sampling_unit": "student (validation row), resampled with replacement",
        "n_resamples": B, "seed": C.SEED, "rng": "numpy.random.default_rng(463); rng.integers(0, 885, size=885) per replicate",
        "indices_sha256": idx_hash.hexdigest(),
        "observed": {"macro_f1_lr": obs_lr, "macro_f1_gb": obs_gb, "diff_lr_minus_gb": obs_diff,
                     "accuracy_lr": accuracy_score(y, p_lr), "accuracy_gb": accuracy_score(y, p_gb)},
        "bootstrap": {"diff_mean": float(boot.diff_lr_minus_gb.mean()),
                      "diff_sd": float(boot.diff_lr_minus_gb.std(ddof=1)),
                      "ci95_diff": [float(lo), float(hi)], "ci95_includes_zero": bool(lo <= 0 <= hi),
                      "ci95_macro_f1_lr": [float(ci_lr[0]), float(ci_lr[1])],
                      "ci95_macro_f1_gb": [float(ci_gb[0]), float(ci_gb[1])],
                      "ci_method": "percentile, numpy.percentile linear interpolation, [2.5, 97.5]"},
        "agreement_counts": {"both_correct": int(disc.loc[True, True]), "lr_only_correct": int(disc.loc[True, False]),
                             "gb_only_correct": int(disc.loc[False, True]), "both_wrong": int(disc.loc[False, False]),
                             "same_prediction": int((p_lr == p_gb).sum())},
        "scope": "frozen models, this 885-student validation sample; does not cover variability from re-running "
                 "training or the hyperparameter search",
    }

    paired.to_csv(out_dir / "q5c_paired_predictions.csv", index=False)
    boot.to_csv(out_dir / "q5c_bootstrap_replicates.csv", index=False)
    (out_dir / "q5c_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    manifest = {
        "question": "Q5(c) paired bootstrap CI, clean validation Macro-F1, LR - GB (task 23)",
        "command": "python scripts/q5c_bootstrap.py"
                   + ("" if out_dir == DEFAULT_OUT.resolve() else f" --out-dir {args.out_dir}")
                   + ("" if SRC == C.OUT_DIR.resolve() else f" --source-dir {args.source_dir}"),
        "class_order": CLASSES, "seed": C.SEED, "n_resamples": B,
        "inputs_sha256": {k: {"path": rel(src(k)), "sha256": sha256_file(src(k))} for k in REL},
        "fields_read": {"splits/student_splits.csv": "row_id and split only (text before the third comma); "
                                                     "SHA-256 is a byte-level integrity digest of the whole file",
                        "q4e_validation_predictions.csv": "model, row_id, y_true, y_pred of logreg and gradient_boosting"},
        "not_read": ["raw data archives", "test inputs and labels", "Q2(c) prediction files"],
        "outputs": ["q5c_paired_predictions.csv", "q5c_bootstrap_replicates.csv", "q5c_summary.json",
                    "q5c_checks.csv", "q5c_manifest.json"],
        "n_checks": len(checks), "n_failed": 0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out_dir / "q5c_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nobserved Macro-F1 LR={obs_lr:.4f} GB={obs_gb:.4f} diff={obs_diff:+.4f}; "
          f"95% CI [{lo:+.4f}, {hi:+.4f}] ({B} paired resamples, student unit)")
    print(f"{len(checks)} checks, 0 failed -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
