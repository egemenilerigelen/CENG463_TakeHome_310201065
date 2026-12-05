"""Q5(a) frozen finalists compared on the common 5-fold training CV (task 21).

Seven classifiers frozen in Q2(b) and Q4(b-d) by training CV alone are compared
on the same five saved train folds. Nothing is refitted: candidate ids and
settings are resolved from the saved selection JSONs, the scores are recomputed
from the saved out-of-fold (OOF) predictions and tied to the saved fold scores.

    Logistic Regression  Q2(b)  q2b_selected.json        q2b_oof_predictions.csv  q2b_grid_fold_scores.csv
    Gaussian NB          Q2(b)  q2b_selected.json        q2b_oof_predictions.csv  q2b_grid_fold_scores.csv
    k-NN                 Q2(b)  q2b_selected.json        q2b_oof_predictions.csv  q2b_grid_fold_scores.csv
    Decision Tree        Q4(b)  q4b_selection.json       q4b_oof_predictions.csv  q4b_fold_scores.csv
    Random Forest        Q4(c)  q4c_selection_frozen.json q4c_oof_predictions.csv q4c_fold_scores.csv
    AdaBoost             Q4(d)  q4d_selection_frozen.json q4d_oof_predictions.csv q4d_fold_scores.csv
    Gradient Boosting    Q4(d)  q4d_selection_frozen.json q4d_oof_predictions.csv q4d_fold_scores.csv

Data boundary: outputs/splits/student_splits.csv is read in two stages.
Stage 1 splits each line only up to the third comma (row_id, split, cv_fold);
the Target remainder is not parsed, and row_id uniqueness is checked before any
merge. Stage 2 parses Target only on the lines of stage-1 train rows and
attaches it one-to-one by row_id. The file's SHA-256 is a byte-level integrity
digest of the whole file and parses no field. The raw archives and all validation/test inputs, labels,
predictions and scores are not opened. The validation prediction files that
Q5(b-d) will use later are recorded as paths only (existence via os.stat).

Checks per candidate: 2,654 unique OOF rows; row_id set equals the train split
and cv_fold equals the saved fold for every row; y_true equals the saved train
Target; zero row_id overlap with validation and test; labels inside the fixed
class order; for the two Q4(d) finalists the role column is mandatory and must
be 'selected' on every row. Per fold, Macro-F1 and Accuracy recomputed from the OOF
predictions must match the source fold scores within 1e-12 (absolute), and the
5-fold mean / sample SD must match the means / SDs stored in the selection JSON
within 1e-12. Any failure prints the candidate and the source file and exits 1.

The folds were also used for tuning, so the comparison is descriptive.

Usage: python scripts/q5a_finalists.py [--out-dir DIR] [--source-dir DIR]
       defaults: --out-dir outputs/q5a, --source-dir outputs (override only for
       negative checks on modified source copies)
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ceng463 import config as C  # noqa: E402  (constants only, no data access)
from ceng463.preprocess import feature_blocks  # noqa: E402

TOL = 1e-12
N_TRAIN = 2654
SRC = C.OUT_DIR                        # source root; --source-dir overrides (used by negative checks)
DEFAULT_OUT = C.OUT_DIR / "q5a"
SPLITS = SRC / "splits" / "student_splits.csv"
MEMBERSHIP_HEADER = "row_id,split,cv_fold,Target"
FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)

# Expected frozen settings (task-21 table); the JSON values must agree.
FINALISTS = [
    {"model": "logreg", "label": "Logistic Regression", "family_type": "linear",
     "question": "Q2(b)", "selection": "q2b/q2b_selected.json", "sel_key": ("selected", "logreg"),
     "oof": "q2b/q2b_oof_predictions.csv", "oof_format": "wide",
     "folds": "q2b/q2b_grid_fold_scores.csv", "fold_cols": ("macro_f1", "accuracy"),
     "json_stats": ("macro_f1_mean", "macro_f1_sd_sample", "accuracy_mean", "accuracy_sd_sample"),
     "expected": {"candidate_id": "lr_C0.1_cwbalanced", "C": 0.1, "class_weight": "balanced"},
     "validation_source": "q4e/q4e_validation_predictions.csv"},
    {"model": "gnb", "label": "Gaussian Naive Bayes", "family_type": "probabilistic",
     "question": "Q2(b)", "selection": "q2b/q2b_selected.json", "sel_key": ("selected", "gnb"),
     "oof": "q2b/q2b_oof_predictions.csv", "oof_format": "wide",
     "folds": "q2b/q2b_grid_fold_scores.csv", "fold_cols": ("macro_f1", "accuracy"),
     "json_stats": ("macro_f1_mean", "macro_f1_sd_sample", "accuracy_mean", "accuracy_sd_sample"),
     "expected": {"candidate_id": "gnb_vs1e-03_raw", "var_smoothing": 0.001, "representation": "raw"},
     "validation_source": "q2c/q2c_predictions_gnb.csv"},
    {"model": "knn", "label": "k-NN", "family_type": "instance-based",
     "question": "Q2(b)", "selection": "q2b/q2b_selected.json", "sel_key": ("selected", "knn"),
     "oof": "q2b/q2b_oof_predictions.csv", "oof_format": "wide",
     "folds": "q2b/q2b_grid_fold_scores.csv", "fold_cols": ("macro_f1", "accuracy"),
     "json_stats": ("macro_f1_mean", "macro_f1_sd_sample", "accuracy_mean", "accuracy_sd_sample"),
     "expected": {"candidate_id": "knn_k9_uniform_b0.5", "n_neighbors": 9, "weights": "uniform",
                  "block_weight": 0.5},
     "validation_source": "q2c/q2c_predictions_knn.csv"},
    {"model": "decision_tree", "label": "Decision Tree", "family_type": "tree",
     "question": "Q4(b)", "selection": "q4b/q4b_selection.json", "sel_key": ("selected",),
     "oof": "q4b/q4b_oof_predictions.csv", "oof_format": "long",
     "folds": "q4b/q4b_fold_scores.csv", "fold_cols": ("cv_macro_f1", "cv_accuracy"),
     "json_stats": ("cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd"),
     "expected": {"candidate_id": "dt_gini_d12_leaf15_ccp0.0005", "criterion": "gini", "max_depth": 12,
                  "min_samples_leaf": 15, "ccp_alpha": 0.0005},
     "validation_source": "q4e/q4e_validation_predictions.csv"},
    {"model": "random_forest", "label": "Random Forest", "family_type": "ensemble (bagging)",
     "question": "Q4(c)", "selection": "q4c/q4c_selection_frozen.json", "sel_key": ("selected",),
     "oof": "q4c/q4c_oof_predictions.csv", "oof_format": "long",
     "folds": "q4c/q4c_fold_scores.csv", "fold_cols": ("cv_macro_f1", "cv_accuracy"),
     "json_stats": ("cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd"),
     "expected": {"candidate_id": "rf_n100_d12_mf1.0", "n_estimators": 100, "max_depth": 12,
                  "max_features": 1.0},
     "validation_source": "q4e/q4e_validation_predictions.csv"},
    {"model": "adaboost", "label": "AdaBoost", "family_type": "ensemble (boosting)",
     "question": "Q4(d)", "selection": "q4d/q4d_selection_frozen.json", "sel_key": ("selected", "adaboost"),
     "oof": "q4d/q4d_oof_predictions.csv", "oof_format": "long",
     "folds": "q4d/q4d_fold_scores.csv", "fold_cols": ("cv_macro_f1", "cv_accuracy"),
     "json_stats": ("cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd"),
     "expected": {"candidate_id": "ada_n200_lr1", "n_estimators": 200, "learning_rate": 1.0},
     "require_role": True,
     "validation_source": "q4e/q4e_validation_predictions.csv"},
    {"model": "gradient_boosting", "label": "Gradient Boosting", "family_type": "ensemble (boosting)",
     "question": "Q4(d)", "selection": "q4d/q4d_selection_frozen.json",
     "sel_key": ("selected", "gradient_boosting"),
     "oof": "q4d/q4d_oof_predictions.csv", "oof_format": "long",
     "folds": "q4d/q4d_fold_scores.csv", "fold_cols": ("cv_macro_f1", "cv_accuracy"),
     "json_stats": ("cv_macro_f1_mean", "cv_macro_f1_sd", "cv_accuracy_mean", "cv_accuracy_sd"),
     "expected": {"candidate_id": "gb_n200_lr0.1", "n_estimators": 200, "learning_rate": 0.1},
     "require_role": True,
     "validation_source": "q4e/q4e_validation_predictions.csv"},
]

# Fixed estimator settings / preprocessing as documented by the producing scripts
# (q2b_tuning.py, q4b_tree_tuning.py, q4c_random_forest.py, q4d_boosting.py, ceng463/preprocess.py).
TREE_PREP = ("tree profile: numeric+ordinal median impute (no scaling); nominal most-frequent impute "
             "-> one-hot (unknown -> all zeros); binary most-frequent impute kept 0/1; fitted on fit rows only")
SCALED_PREP = ("scaled profile: numeric+ordinal median impute -> StandardScaler; nominal most-frequent impute "
               "-> one-hot (unknown -> all zeros); binary most-frequent impute kept 0/1; fitted on fit rows only")
PREPROCESSING = {
    "logreg": {"profile": "scaled", "description": SCALED_PREP,
               "fixed_estimator": "LogisticRegression(solver='lbfgs', max_iter=2000, random_state=463)"},
    "gnb": {"profile": "gnb",
            "description": "gnb profile: only the 10 numeric+ordinal inputs, median impute, nothing else "
                           "(representation 'raw' = no log1p step); fitted on fit rows only",
            "input_columns": BLOCKS["numeric"],
            "fixed_estimator": "GaussianNB"},
    "knn": {"profile": "scaled", "description": SCALED_PREP + "; then the transformed nominal+binary columns "
            "are multiplied by sqrt(block_weight) so block_weight scales their share of the squared "
            "Euclidean distance (numeric block unchanged)",
            "block_weight_nominal_binary": 0.5, "block_scale_factor_sqrt": float(np.sqrt(0.5)),
            "fixed_estimator": "KNeighborsClassifier(metric='euclidean')"},
    "decision_tree": {"profile": "tree", "description": TREE_PREP,
                      "fixed_estimator": "DecisionTreeClassifier(class_weight=None, random_state=463), other defaults"},
    "random_forest": {"profile": "tree", "description": TREE_PREP,
                      "fixed_estimator": "RandomForestClassifier(bootstrap=True, max_samples=None, "
                                         "class_weight=None, n_jobs=1, random_state=463), other defaults"},
    "adaboost": {"profile": "tree", "description": TREE_PREP,
                 "fixed_estimator": "AdaBoostClassifier(random_state=463) defaults: depth-1 stump, "
                                    "algorithm='deprecated' (= SAMME in sklearn 1.6)"},
    "gradient_boosting": {"profile": "tree", "description": TREE_PREP,
                          "fixed_estimator": "GradientBoostingClassifier(random_state=463) defaults: "
                                             "loss='log_loss', max_depth=3, subsample=1.0"},
}

checks = []


class CheckFailed(Exception):
    pass


def check(name, ok, detail="", candidate="", source=""):
    checks.append({"candidate_id": candidate, "check": name, "pass": bool(ok),
                   "source": source, "detail": str(detail)})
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


def _data_lines(path, check_header):
    """(line_no, text) of the data lines; the header is checked once, nothing is tokenised here."""
    with open(path, newline="") as f:
        header = f.readline().rstrip("\r\n")
        if check_header:
            check("membership: header is row_id,split,cv_fold,Target", header == MEMBERSHIP_HEADER, header,
                  "membership", rel(path))
        for i, line in enumerate(f, start=2):
            line = line.rstrip("\r\n")
            if line:
                yield i, line


def read_membership():
    """Two stages. (1) row_id, split, cv_fold for every row: only the text before the third comma
    is split, the Target field is left as an untouched remainder. Uniqueness of row_id is checked
    before anything is merged. (2) Target is parsed (csv) only on the lines of stage-1 train rows
    and attached one-to-one by row_id."""
    src = rel(SPLITS)
    # ---- stage 1: membership fields only ----
    rows = []
    for i, line in _data_lines(SPLITS, check_header=True):
        parts = line.split(",", 3)          # parts[3] = unparsed remainder (Target), never inspected
        if len(parts) != 4:
            check(f"membership: line {i} has 4 fields", False, line[:40], "membership", src)
        rows.append((int(parts[0]), parts[1], int(parts[2])))
    mem = pd.DataFrame(rows, columns=["row_id", "split", "cv_fold"])
    dup = mem.row_id[mem.row_id.duplicated(keep=False)]
    check("membership: row_id unique (checked before any merge)", dup.empty,
          f"duplicated row_id(s): {sorted(set(dup))[:10]}" if len(dup) else "0 duplicates", "membership", src)
    check("membership: split values in {train, val, test}", set(mem.split) <= {"train", "val", "test"},
          sorted(set(mem.split)), "membership", src)
    train_ids = set(mem.row_id[mem.split == "train"])

    # ---- stage 2: Target for train rows only ----
    target = {}
    for i, line in _data_lines(SPLITS, check_header=False):
        rid = int(line.split(",", 1)[0])
        if rid not in train_ids:
            continue                         # non-train line: Target is not parsed
        (row_id, split, fold, tgt), = csv.reader([line])
        if split != "train" or rid in target:
            check(f"membership: train row {rid} parsed once with split=train", False,
                  f"line {i}", "membership", src)
        target[rid] = tgt
    check("membership: Target parsed one-to-one for every train row_id",
          set(target) == train_ids and len(target) == len(train_ids),
          f"train={len(train_ids)} targets={len(target)}", "membership", src)
    train = mem[mem.split == "train"].set_index("row_id", verify_integrity=True).sort_index()
    train["Target"] = pd.Series(target)
    return mem, train


def resolve_selection(fin, cache):
    path = SRC / fin["selection"]
    if path not in cache:
        cache[path] = json.loads(path.read_text())
    sel = cache[path]
    node = sel
    for k in fin["sel_key"]:
        node = node[k]
    return sel, node


def load_oof(fin, cid, cache):
    path = SRC / fin["oof"]
    if path not in cache:
        cache[path] = pd.read_csv(path)
    df = cache[path]
    src = rel(path)
    if fin["oof_format"] == "wide":
        need = ["row_id", "fold", "y_true", cid]
        check("oof: required columns present", set(need) <= set(df.columns),
              sorted(set(need) - set(df.columns)), cid, src)
        out = df[need].rename(columns={"fold": "cv_fold", cid: "y_pred"})
    else:
        need = ["candidate_id", "row_id", "cv_fold", "y_true", "y_pred"] + (["role"] if fin.get("require_role") else [])
        check("oof: required columns present" + (" (role mandatory)" if fin.get("require_role") else ""),
              set(need) <= set(df.columns), f"missing={sorted(set(need) - set(df.columns))}", cid, src)
        out = df.loc[df.candidate_id == cid, need[1:]]
    return out.reset_index(drop=True)


def metrics(y, p):
    return (f1_score(y, p, labels=C.CLASS_ORDER, average="macro", zero_division=0),
            accuracy_score(y, p))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT), help="output directory (default outputs/q5a)")
    ap.add_argument("--source-dir", default=str(C.OUT_DIR),
                    help="root holding splits/, q2b/, q4b/, q4c/, q4d/ (default outputs/; for negative checks)")
    args = ap.parse_args()
    global SRC, SPLITS
    SRC = Path(args.source_dir).resolve()
    SPLITS = SRC / "splits" / "student_splits.csv"
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    status = 0
    fold_rows, manifest_cands = [], []
    try:
        mem, train = read_membership()
        val_ids = set(mem.row_id[mem.split == "val"])
        test_ids = set(mem.row_id[mem.split == "test"])
        train_ids = set(train.index)
        check("membership: 2,654 train rows", len(train_ids) == N_TRAIN, len(train_ids), "membership", rel(SPLITS))
        folds_seen = sorted(int(k) for k in train.cv_fold.unique())
        check("membership: train folds are 0..4, no -1", folds_seen == list(range(C.N_FOLDS)),
              folds_seen, "membership", rel(SPLITS))
        check("membership: train/val/test row_ids disjoint",
              not (train_ids & val_ids) and not (train_ids & test_ids) and not (val_ids & test_ids),
              f"val={len(val_ids)} test={len(test_ids)}", "membership", rel(SPLITS))
        check("membership: train Target inside class order", set(train.Target) <= set(C.CLASS_ORDER),
              sorted(set(train.Target)), "membership", rel(SPLITS))
        fold_n = train.cv_fold.value_counts().sort_index()

        sel_cache, oof_cache, fold_cache = {}, {}, {}
        for fin in FINALISTS:
            exp = fin["expected"]
            cid = exp["candidate_id"]
            sel_path, oof_path, fold_path = SRC / fin["selection"], SRC / fin["oof"], SRC / fin["folds"]

            # ---- settings from the selection JSON ----
            sel, node = resolve_selection(fin, sel_cache)
            src = rel(sel_path)
            check("selection: candidate_id matches task table", node.get("candidate_id") == cid,
                  node.get("candidate_id"), cid, src)
            for k, v in exp.items():
                if k == "candidate_id":
                    continue
                got = node.get(k)
                ok = (np.isclose(float(got), float(v), rtol=0, atol=0) if isinstance(v, (int, float))
                      else got == v)
                check(f"selection: {k} = {v}", ok, got, cid, src)
            if fin["model"] in ("random_forest", "adaboost", "gradient_boosting"):
                check("selection: file is the frozen selection",
                      sel.get("frozen") is True or "frozen" in sel.get("question", ""),
                      sel.get("question"), cid, src)

            # ---- OOF predictions ----
            oof = load_oof(fin, cid, oof_cache)
            src = rel(oof_path)
            check("oof: 2,654 rows", len(oof) == N_TRAIN, len(oof), cid, src)
            check("oof: row_id unique", oof.row_id.is_unique, oof.row_id.duplicated().sum(), cid, src)
            check("oof: row_id set equals train split", set(oof.row_id) == train_ids,
                  f"missing={len(train_ids - set(oof.row_id))} extra={len(set(oof.row_id) - train_ids)}", cid, src)
            check("oof: zero overlap with validation", not (set(oof.row_id) & val_ids),
                  len(set(oof.row_id) & val_ids), cid, src)
            check("oof: zero overlap with test", not (set(oof.row_id) & test_ids),
                  len(set(oof.row_id) & test_ids), cid, src)
            o = oof.set_index("row_id").sort_index()
            check("oof: cv_fold equals saved fold for every row", (o.cv_fold == train.cv_fold).all(),
                  int((o.cv_fold != train.cv_fold).sum()), cid, src)
            check("oof: y_true equals saved train Target", (o.y_true == train.Target).all(),
                  int((o.y_true != train.Target).sum()), cid, src)
            check("oof: y_pred inside class order", set(o.y_pred) <= set(C.CLASS_ORDER),
                  sorted(set(o.y_pred)), cid, src)
            if fin.get("require_role"):
                bad = int((o.role != "selected").sum())
                check("oof: role == selected on every row", bad == 0,
                      f"non-selected rows={bad} values={sorted(set(o.role.astype(str)))}", cid, src)

            # ---- fold scores ----
            if fold_path not in fold_cache:
                fold_cache[fold_path] = pd.read_csv(fold_path)
            fs = fold_cache[fold_path]
            fs = fs[fs.candidate_id == cid].set_index("fold").sort_index()
            src = rel(fold_path)
            check("fold scores: exactly folds 0..4", list(fs.index) == list(range(C.N_FOLDS)),
                  list(fs.index), cid, src)
            if "n_eval" in fs.columns:
                check("fold scores: n_eval equals saved fold size", (fs.n_eval == fold_n).all(),
                      fs.n_eval.tolist(), cid, src)
            mcol, acol = fin["fold_cols"]
            f1s, accs = [], []
            for k in range(C.N_FOLDS):
                part = o[o.cv_fold == k]
                f1, acc = metrics(part.y_true, part.y_pred)
                d_f1, d_acc = abs(f1 - fs.loc[k, mcol]), abs(acc - fs.loc[k, acol])
                check(f"fold {k}: Macro-F1 and Accuracy match source", d_f1 <= TOL and d_acc <= TOL,
                      f"|dF1|={d_f1:.1e} |dAcc|={d_acc:.1e}", cid, src)
                f1s.append(f1)
                accs.append(acc)
                fold_rows.append({"model": fin["model"], "candidate_id": cid, "fold": k,
                                  "n_eval": len(part), "macro_f1": f1, "accuracy": acc,
                                  "source_macro_f1": fs.loc[k, mcol], "source_accuracy": fs.loc[k, acol],
                                  "abs_diff_macro_f1": d_f1, "abs_diff_accuracy": d_acc})

            # ---- 5-fold mean / sample SD vs selection JSON ----
            stats = (np.mean(f1s), np.std(f1s, ddof=1), np.mean(accs), np.std(accs, ddof=1))
            src = rel(sel_path)
            for name, val, key in zip(("Macro-F1 mean", "Macro-F1 SD", "Accuracy mean", "Accuracy SD"),
                                      stats, fin["json_stats"]):
                d = abs(val - float(node[key]))
                check(f"summary: {name} matches selection JSON", d <= TOL, f"|d|={d:.1e}", cid, src)

            params = {k: v for k, v in exp.items() if k != "candidate_id"}
            manifest_cands.append({
                "model": fin["model"], "label": fin["label"], "family_type": fin["family_type"],
                "candidate_id": cid, "frozen_in": fin["question"], "params": params,
                "preprocessing": PREPROCESSING[fin["model"]],
                "selection_rule": sel.get("selection_rule"),
                "sources": {
                    "selection": {"path": rel(sel_path), "sha256": sha256_file(sel_path),
                                  "key": "/".join(fin["sel_key"])},
                    "oof_predictions": {"path": rel(oof_path), "sha256": sha256_file(oof_path),
                                        "format": fin["oof_format"]},
                    "fold_scores": {"path": rel(fold_path), "sha256": sha256_file(fold_path),
                                    "metric_columns": list(fin["fold_cols"])},
                },
                "validation_predictions_for_later": {
                    "path": "outputs/" + fin["validation_source"],
                    "exists": os.path.exists(SRC / fin["validation_source"]),
                    "read_in_this_run": False},
            })

        check("all 7 candidates share identical row_id -> cv_fold assignment", len(manifest_cands) == 7,
              "each matched the saved membership")
    except CheckFailed as e:
        print(f"\nSTOP: {e}", file=sys.stderr)
        status = 1

    # ---- outputs ----
    pd.DataFrame(checks).to_csv(out_dir / "q5a_checks.csv", index=False)
    if status:
        print(f"wrote {out_dir / 'q5a_checks.csv'} (failed run; no results written)")
        return status

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(out_dir / "q5a_fold_scores.csv", index=False)
    g = folds.groupby(["model", "candidate_id"], sort=False)
    summ = g.agg(n_folds=("fold", "size"),
                 macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", lambda s: s.std(ddof=1)),
                 macro_f1_min=("macro_f1", "min"), macro_f1_max=("macro_f1", "max"),
                 accuracy_mean=("accuracy", "mean"), accuracy_sd=("accuracy", lambda s: s.std(ddof=1)),
                 accuracy_min=("accuracy", "min"), accuracy_max=("accuracy", "max")).reset_index()
    fam = {f["model"]: f["family_type"] for f in FINALISTS}
    summ.insert(2, "family_type", summ.model.map(fam))
    summ["rank_macro_f1_mean"] = summ.macro_f1_mean.rank(ascending=False, method="min").astype(int)
    summ["rank_accuracy_mean"] = summ.accuracy_mean.rank(ascending=False, method="min").astype(int)
    summ["n_folds_best_macro_f1"] = summ.candidate_id.map(
        folds.loc[folds.groupby("fold").macro_f1.idxmax()].candidate_id.value_counts()).fillna(0).astype(int)
    summ = summ.sort_values("rank_macro_f1_mean", kind="stable").reset_index(drop=True)
    summ.to_csv(out_dir / "q5a_cv_summary.csv", index=False)

    manifest = {
        "question": "Q5(a) frozen finalists on the common 5-fold training CV (task 21)",
        "command": "python scripts/q5a_finalists.py"
                   + ("" if out_dir == DEFAULT_OUT.resolve() else f" --out-dir {args.out_dir}")
                   + ("" if SRC == C.OUT_DIR.resolve() else f" --source-dir {args.source_dir}"),
        "interpretation": "descriptive: the same folds were used for tuning/selection in Q2(b) and Q4(b-d)",
        "seed": C.SEED, "class_order": C.CLASS_ORDER,
        "raw_input_pool": {"n": len(FEATURES), "columns": FEATURES},
        "folds": {"n_folds": C.N_FOLDS, "source": rel(SPLITS), "sha256": sha256_file(SPLITS),
                  "sha256_scope": "byte-level integrity digest of the whole membership file; "
                                  "hashing does not parse any field",
                  "n_train_rows": N_TRAIN, "eval_rows_per_fold": fold_n.astype(int).tolist(),
                  "fields_read": "stage 1: row_id, split, cv_fold for all rows (Target remainder not split); "
                                 "row_id uniqueness checked before merging; stage 2: Target parsed only on "
                                 "train-row lines, attached one-to-one by row_id"},
        "not_read": ["data/raw archives", "validation/test inputs, labels, predictions and scores"],
        "metric_definitions": {
            "macro_f1": "f1_score(labels=class_order, average='macro', zero_division=0) per fold",
            "accuracy": "accuracy_score per fold",
            "mean": "unweighted mean over 5 folds", "sd": "sample SD over 5 folds (ddof=1)",
            "tolerance_abs": TOL},
        "candidates": manifest_cands,
        "n_checks": len(checks), "n_failed": int((~pd.DataFrame(checks)["pass"]).sum()),
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (out_dir / "q5a_candidate_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    with pd.option_context("display.width", 200, "display.precision", 4):
        print("\n", summ[["model", "candidate_id", "macro_f1_mean", "macro_f1_sd", "accuracy_mean",
                          "accuracy_sd", "rank_macro_f1_mean", "n_folds_best_macro_f1"]].to_string(index=False))
    print(f"\n{len(checks)} checks, 0 failed; {len(folds)} fold rows, {len(summ)} finalists -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
