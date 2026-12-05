"""Q5(b) robustness of the seven frozen finalists when 1st-semester records are unavailable (task 22).

Scenario. At prediction time the six 1st-semester academic fields (C.TIER_SEM1) are missing
for some validation students. Severities (nested masks on the same 885 validation students):

    nominal 0 % / 10 % / 25 % / 50 %   ->   0 / 89 / 221 / 443 masked students

Mask order: the 885 validation row_ids in ascending order are permuted once with
numpy.random.default_rng(463).permutation; level k masks the first n_k ids of that order,
so every level contains the previous one. On a copy of the clean validation frame only the
masked students' six TIER_SEM1 cells are set to NaN; the other 18 inputs, the target, the
ids and every unmasked row are unchanged (structural zeros keep their values). Every model
sees the same masks and the same 885 evaluation rows. The fitted imputer of each pipeline
(median of the train rows) is what replaces the NaN cells.

Models. The seven finalists of outputs/q5a/q5a_candidate_manifest.json, built with the Q2/Q4
constructors (q2b_tuning.make_model for LR/GNB/k-NN, q4e_validation_importance.make_model for
the four tree models). Each pipeline is fit once on the 2,654 clean train rows; the same fit
is used for every level. Validation rows are only transformed, predicted and scored.

Data boundary. Membership: stage 1 reads row_id/split/cv_fold for all rows (only the text
before the third comma); the test row_ids are used for the disjointness check only.
Raw archive (hash pinned): only the train and validation lines, only the 24 allowed inputs +
Target, are parsed (q4e parse_split, which also reads the membership Target only on those
lines). Final-test inputs and labels are never parsed.

Checks. Fit rows = train membership; learned preprocessing = train statistics; mask counts,
nesting, exactly 6 x n_masked changed cells (all in TIER_SEM1 of masked rows); level-0 class
predictions == saved Q4(e) (LR + 4 trees) and Q2(c) (GNB, k-NN) predictions row by row with
the same row_id and y_true; on unmasked rows the predictions equal level 0 at every level.
A mismatch prints the candidate and the source file and exits 1.

Outputs (default outputs/q5b): q5b_masks.csv, q5b_predictions.csv, q5b_scores.csv (28 rows),
q5b_macro_f1_vs_severity.{png,pdf} (drawn from q5b_scores.csv), q5b_fit_log.csv,
q5b_checks.csv, q5b_manifest.json.

Usage: python scripts/q5b_robustness.py [--out-dir DIR]
"""
import argparse
import csv
import hashlib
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
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
import q4e_validation_importance as Q4E  # noqa: E402  (constructors and train/val parser)
from q2b_tuning import make_model as q2b_make_model  # noqa: E402

OUT = C.OUT_DIR
SPLITS = C.SPLIT_DIR / "student_splits.csv"
Q5A_MANIFEST = OUT / "q5a" / "q5a_candidate_manifest.json"
FEATURES = list(C.FEATURES_MAIN)
SEM1 = list(C.TIER_SEM1)
CLASSES = list(C.CLASS_ORDER)
LEVELS = [(0, 0), (10, 89), (25, 221), (50, 443)]       # (nominal %, masked students)
N_TRAIN, N_VAL = 2654, 885
MODEL_ORDER = ["logreg", "gnb", "knn", "decision_tree", "random_forest", "adaboost", "gradient_boosting"]
LABELS = {"logreg": "Logistic Regression", "gnb": "Gaussian NB", "knn": "k-NN", "decision_tree": "Decision Tree",
          "random_forest": "Random Forest", "adaboost": "AdaBoost", "gradient_boosting": "Gradient Boosting"}
# Validation prediction sources for the level-0 tie (file, model column value or None for single-model files)
VAL_SOURCES = {"logreg": ("q4e/q4e_validation_predictions.csv", "logreg"),
               "decision_tree": ("q4e/q4e_validation_predictions.csv", "decision_tree"),
               "random_forest": ("q4e/q4e_validation_predictions.csv", "random_forest"),
               "adaboost": ("q4e/q4e_validation_predictions.csv", "adaboost"),
               "gradient_boosting": ("q4e/q4e_validation_predictions.csv", "gradient_boosting"),
               "gnb": ("q2c/q2c_predictions_gnb.csv", None),
               "knn": ("q2c/q2c_predictions_knn.csv", None)}
# dataviz reference categorical palette, fixed slot order (light mode) + marker as secondary encoding
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X"]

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


def read_membership():
    """row_id/split/cv_fold for every row; the Target remainder is not split here."""
    rows = []
    with open(SPLITS, newline="") as f:
        header = f.readline().rstrip("\r\n")
        check("membership: header", header == "row_id,split,cv_fold,Target", header, "membership", rel(SPLITS))
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                rid, split, fold, _rest = line.split(",", 3)
                rows.append((int(rid), split, int(fold)))
    mem = pd.DataFrame(rows, columns=["row_id", "split", "cv_fold"])
    check("membership: row_id unique", mem.row_id.is_unique, int(mem.row_id.duplicated().sum()),
          "membership", rel(SPLITS))
    return mem


def load_finalists():
    man = json.loads(Q5A_MANIFEST.read_text())
    cands = {c["model"]: c for c in man["candidates"]}
    check("q5a manifest: the seven finalists", sorted(cands) == sorted(MODEL_ORDER), sorted(cands),
          source=rel(Q5A_MANIFEST))
    for m in MODEL_ORDER:
        sel = cands[m]["sources"]["selection"]
        got = sha256_file(ROOT / sel["path"])
        check("q5a manifest: selection file SHA-256 unchanged", got == sel["sha256"], got[:16],
              cands[m]["candidate_id"], sel["path"])
    return man, cands


def build(m, params):
    if m == "logreg":
        return q2b_make_model({"family": "logreg", "C": params["C"], "class_weight": params["class_weight"]})
    if m == "gnb":
        return q2b_make_model({"family": "gnb", "var_smoothing": params["var_smoothing"],
                               "representation": params["representation"]})
    if m == "knn":
        return q2b_make_model({"family": "knn", "n_neighbors": int(params["n_neighbors"]),
                               "weights": params["weights"], "block_weight": params["block_weight"]})
    return Q4E.make_model(m, params)


def prep_from_train(m, pipe, Xtr):
    prep = pipe.named_steps["prep"]
    if m == "gnb":
        med = Xtr[prep.transformers_[0][2]].median().to_numpy()
        stats = prep.named_transformers_["num"].named_steps["impute"].statistics_
        return bool(np.allclose(stats, med, rtol=0, atol=0))
    return Q4E.prep_learned_from_train(prep, Xtr, scaled=m in ("logreg", "knn"))


def aligned_proba(pipe, X):
    order = [list(pipe.classes_).index(c) for c in CLASSES]
    return pipe.predict_proba(X)[:, order]


def plot(scores, out_dir):
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#9c9c9c")
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for i, m in enumerate(MODEL_ORDER):
        s = scores[scores.model == m].sort_values("level_pct")
        ax.plot(s.level_pct, s.macro_f1, color=COLORS[i], marker=MARKERS[i], markersize=6, linewidth=2,
                markeredgecolor="white", markeredgewidth=0.8, label=LABELS[m])
    ax.set_xticks([lv for lv, _ in LEVELS])
    ax.set_xticklabels([f"{lv}%\n(n={n})" for lv, n in LEVELS])
    ax.set_xlabel("Validation students with all six 1st-semester fields missing")
    ax.set_ylabel("Validation Macro-F1 (885 students)")
    ax.tick_params(colors="#444444")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.set_title("Macro-F1 vs. 1st-semester missingness (same nested masks for all models)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out_dir / "q5b_macro_f1_vs_severity.png", dpi=200)
    fig.savefig(out_dir / "q5b_macro_f1_vs_severity.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(OUT / "q5b"), help="output directory (default outputs/q5b)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    try:
        status = run(out_dir, args)
    except CheckFailed as e:
        print(f"\nSTOP: {e}", file=sys.stderr)
        status = 1
    pd.DataFrame(checks).to_csv(out_dir / "q5b_checks.csv", index=False)
    if status:
        print(f"wrote {out_dir / 'q5b_checks.csv'} (failed run)")
    return status


def run(out_dir, args):
    # ---- settings, membership, data --------------------------------------------------------------------
    man, cands = load_finalists()
    mem = read_membership()
    train_ids = np.sort(mem.row_id[mem.split == "train"].to_numpy())
    val_ids = np.sort(mem.row_id[mem.split == "val"].to_numpy())
    test_ids = set(mem.row_id[mem.split == "test"])
    check("membership: 2,654 train / 885 validation, disjoint from each other and from test",
          len(train_ids) == N_TRAIN and len(val_ids) == N_VAL and not set(train_ids) & set(val_ids)
          and not (set(train_ids) | set(val_ids)) & test_ids,
          f"train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}", "membership", rel(SPLITS))

    raw, raw_sha = Q4E.read_raw()
    tr, tr_lab = Q4E.parse_split(raw, mem, "train")
    va, va_lab = Q4E.parse_split(raw, mem, "val")
    parsed = ["train", "val"]
    del raw
    check("raw parse: train/val frames = membership ids, columns = 24 inputs + Target, no test row",
          np.array_equal(tr.row_id.to_numpy(), train_ids) and np.array_equal(va.row_id.to_numpy(), val_ids)
          and set(tr.columns) == set(va.columns) == set(FEATURES) | {C.TARGET, "row_id"}
          and not (set(tr.row_id) | set(va.row_id)) & test_ids,
          f"train={len(tr)} val={len(va)}", source="data/raw/" + C.SOURCES["student"]["zip_name"])
    check("raw labels == membership labels on train and validation lines",
          (tr_lab.reindex(tr.row_id).to_numpy() == tr[C.TARGET].to_numpy()).all()
          and (va_lab.reindex(va.row_id).to_numpy() == va[C.TARGET].to_numpy()).all(), "", "membership",
          rel(SPLITS))
    check("model inputs: 24 allowed fields (enrolment + 1st semester); SEM1 block = 6 fields",
          FEATURES == C.TIER_ENROLLMENT + C.TIER_SEM1 and len(FEATURES) == 24 and len(SEM1) == 6
          and set(SEM1) <= set(FEATURES), len(FEATURES))
    check("clean train and validation inputs contain no NaN", not tr[FEATURES].isna().any().any()
          and not va[FEATURES].isna().any().any(), "")
    Xtr, ytr = tr[FEATURES], tr[C.TARGET]
    Xva, yva = va[FEATURES], va[C.TARGET].to_numpy()

    # ---- nested masks ------------------------------------------------------------------------------------
    order = np.random.default_rng(C.SEED).permutation(val_ids)
    pos = {rid: i for i, rid in enumerate(order)}
    masks = pd.DataFrame({"row_id": val_ids, "mask_rank": [pos[r] for r in val_ids]})
    level_sets = {}
    for lv, n in LEVELS:
        ids = set(order[:n].tolist())
        level_sets[lv] = ids
        masks[f"masked_{lv}pct"] = masks.row_id.isin(ids)
    check("mask order: permutation of the 885 validation ids", sorted(order.tolist()) == val_ids.tolist(),
          len(order))
    prev = set()
    for lv, n in LEVELS:
        ids = level_sets[lv]
        check(f"mask {lv}%: {n} students, contains previous level", len(ids) == n and prev <= ids,
              f"n={len(ids)} frac={len(ids) / N_VAL:.4f}")
        prev = ids
    corrupted = {}
    for lv, n in LEVELS:
        Xc = Xva.copy()
        idx = Xc.index.isin(level_sets[lv])
        Xc.loc[idx, SEM1] = np.nan
        diff = ~((Xc == Xva) | (Xc.isna() & Xva.isna()))
        changed_rows = set(Xc.index[diff.any(axis=1)])
        check(f"mask {lv}%: exactly 6 x {n} changed cells, all TIER_SEM1 of masked rows, other 18 inputs intact",
              int(diff.to_numpy().sum()) == 6 * n and int(diff[SEM1].to_numpy().sum()) == 6 * n
              and changed_rows == level_sets[lv] and bool(Xc.loc[idx, SEM1].isna().all().all())
              and Xc.drop(columns=SEM1).equals(Xva.drop(columns=SEM1)), int(diff.to_numpy().sum()))
        corrupted[lv] = Xc

    # ---- fit once, predict every level ---------------------------------------------------------------------
    preds, fit_log, val_src = [], [], {}
    for m in MODEL_ORDER:
        c = cands[m]
        cid = c["candidate_id"]
        pipe = build(m, c["params"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pipe.fit(Xtr, ytr)
        ok_prep = prep_from_train(m, pipe, Xtr)
        check("fit: 2,654 train rows only, 24 inputs, preprocessing learned from train rows",
              np.array_equal(Xtr.index.to_numpy(), train_ids) and pipe.n_features_in_ == 24 and ok_prep
              and list(pipe.classes_) == sorted(CLASSES), f"prep_from_train={ok_prep}", cid)
        n_warn_pred = 0
        for lv, n in LEVELS:
            with warnings.catch_warnings(record=True) as wp:
                warnings.simplefilter("always")
                yp = pipe.predict(corrupted[lv])
                P = aligned_proba(pipe, corrupted[lv])
            n_warn_pred += len(wp)
            check(f"level {lv}%: predict == argmax of aligned predict_proba",
                  (np.array(CLASSES)[P.argmax(axis=1)] == yp).all(), "", cid)
            for j, rid in enumerate(val_ids):
                preds.append((m, cid, lv, n, rid, rid in level_sets[lv], yva[j], yp[j], *P[j]))
        fit_log.append({"model": m, "candidate_id": cid, "n_fit_rows": len(Xtr), "fit_row_ids_equal_train": True,
                        "n_features_in": pipe.n_features_in_, "prep_learned_from_train": ok_prep,
                        "profile": c["preprocessing"]["profile"], "params": json.dumps(c["params"]),
                        "n_warnings_fit": len(w), "n_warnings_predict_all_levels": n_warn_pred,
                        "warning_kinds": "; ".join(sorted({f"{x.category.__name__}: {str(x.message)[:60]}"
                                                           for x in list(w)}))})
    pr = pd.DataFrame(preds, columns=["model", "candidate_id", "level_pct", "n_masked", "row_id", "masked",
                                      "y_true", "y_pred", "p_Dropout", "p_Enrolled", "p_Graduate"])

    # ---- level 0 tie to saved validation predictions ------------------------------------------------------
    cache = {}
    for m in MODEL_ORDER:
        f, key = VAL_SOURCES[m]
        path = OUT / f
        if path not in cache:
            cache[path] = pd.read_csv(path)
        s = cache[path]
        if key is not None:
            s = s[s.model == key]
        s = s.sort_values("row_id").reset_index(drop=True)
        mine = pr[(pr.model == m) & (pr.level_pct == 0)].sort_values("row_id").reset_index(drop=True)
        cid = cands[m]["candidate_id"]
        check("level 0: same 885 row_ids and y_true as saved validation predictions",
              len(s) == N_VAL and np.array_equal(s.row_id.to_numpy(), mine.row_id.to_numpy())
              and (s.y_true.to_numpy() == mine.y_true.to_numpy()).all(), f"n={len(s)}", cid, rel(path))
        n_mis = int((s.y_pred.to_numpy() != mine.y_pred.to_numpy()).sum())
        check("level 0: class predictions identical to saved validation predictions", n_mis == 0,
              f"mismatches={n_mis}", cid, rel(path))
        dp = float(np.abs(s[["p_Dropout", "p_Enrolled", "p_Graduate"]].to_numpy()
                          - mine[["p_Dropout", "p_Enrolled", "p_Graduate"]].to_numpy()).max())
        val_src[m] = {"path": rel(path), "sha256": sha256_file(path),
                      "model_filter": key, "max_abs_proba_diff_level0": dp}
        for r in fit_log:
            if r["model"] == m:
                r["level0_max_abs_proba_diff_vs_saved"] = dp

    # ---- row-local corruption: unmasked rows keep the level-0 prediction ----------------------------------
    base = pr[pr.level_pct == 0].set_index(["model", "row_id"]).y_pred
    for m in MODEL_ORDER:
        for lv, n in LEVELS[1:]:
            cur = pr[(pr.model == m) & (pr.level_pct == lv)].set_index(["model", "row_id"])
            um = cur[~cur.masked]
            n_diff = int((um.y_pred != base.loc[um.index]).sum())
            check(f"level {lv}%: predictions of the {N_VAL - n} unmasked students equal level 0", n_diff == 0,
                  n_diff, cands[m]["candidate_id"])

    # ---- scores ------------------------------------------------------------------------------------------
    rows = []
    for m in MODEL_ORDER:
        clean = None
        for lv, n in LEVELS:
            s = pr[(pr.model == m) & (pr.level_pct == lv)]
            f1 = f1_score(s.y_true, s.y_pred, labels=CLASSES, average="macro", zero_division=0)
            clean = f1 if lv == 0 else clean
            b = base.loc[m].reindex(s.row_id).to_numpy()
            vc = s.y_pred.value_counts()
            rows.append({"model": m, "candidate_id": cands[m]["candidate_id"], "level_pct": lv, "n_masked": n,
                         "frac_masked": n / N_VAL, "n_eval": len(s), "macro_f1": f1,
                         "macro_f1_clean": clean, "drop_clean_minus_level": clean - f1,
                         "accuracy": accuracy_score(s.y_true, s.y_pred),
                         "n_pred_changed_vs_clean": int((s.y_pred.to_numpy() != b).sum()),
                         **{f"n_pred_{c}": int(vc.get(c, 0)) for c in CLASSES}})
    scores = pd.DataFrame(rows)
    check("score table: 7 models x 4 levels = 28 rows, 885 rows each",
          len(scores) == 28 and (scores.n_eval == N_VAL).all(), len(scores))

    masks.sort_values("mask_rank").to_csv(out_dir / "q5b_masks.csv", index=False)
    pr.to_csv(out_dir / "q5b_predictions.csv", index=False)
    scores.to_csv(out_dir / "q5b_scores.csv", index=False)
    pd.DataFrame(fit_log).to_csv(out_dir / "q5b_fit_log.csv", index=False)
    plot(pd.read_csv(out_dir / "q5b_scores.csv"), out_dir)

    manifest = {
        "question": "Q5(b) robustness: 1st-semester academic fields missing for part of the validation students (task 22)",
        "command": "python scripts/q5b_robustness.py" + ("" if out_dir == (OUT / "q5b").resolve()
                                                          else f" --out-dir {args.out_dir}"),
        "scenario": {"fields_set_to_nan": SEM1, "levels": [{"nominal_pct": lv, "n_masked": n,
                                                              "frac_masked": n / N_VAL} for lv, n in LEVELS],
                     "mask_rule": "numpy.random.default_rng(463).permutation of the 885 validation row_ids in "
                                  "ascending order; level k masks the first n_k ids (nested)",
                     "untouched": "fit rows, targets, ids, the other 18 inputs, unmasked validation rows",
                     "nan_handling": "each pipeline's fitted median imputer (train statistics) fills the NaN cells"},
        "fit": "each pipeline fit once on the 2,654 clean train rows; same fit used at all levels",
        "evaluate": "the same 885 validation rows at every level; Macro-F1 with labels=" + ",".join(CLASSES),
        "drop_definition": "macro_f1(level 0) - macro_f1(level); sign kept",
        "seed": C.SEED, "class_order": CLASSES, "raw_inputs": FEATURES,
        "candidates": {m: {"candidate_id": cands[m]["candidate_id"], "params": cands[m]["params"],
                           "preprocessing": cands[m]["preprocessing"]} for m in MODEL_ORDER},
        "rows": {"parsed_splits": parsed, "final_test": "inputs and labels not parsed; test row_ids used only "
                                                        "for the disjointness check"},
        "inputs_sha256": {
            "raw_zip": {"path": "data/raw/" + C.SOURCES["student"]["zip_name"], "sha256": raw_sha,
                        "note": "byte-level integrity digest of the archive; only train/val lines parsed"},
            "student_splits.csv": {"path": rel(SPLITS), "sha256": sha256_file(SPLITS),
                                   "note": "byte-level integrity digest; row_id/split/cv_fold for all rows, "
                                           "Target only on train/val lines"},
            "q5a_candidate_manifest.json": {"path": rel(Q5A_MANIFEST), "sha256": sha256_file(Q5A_MANIFEST)},
            "selection_files": {cands[m]["sources"]["selection"]["path"]: cands[m]["sources"]["selection"]["sha256"]
                                for m in MODEL_ORDER},
            "validation_predictions_level0_tie": val_src,
            "code_reused": {"scripts/q2b_tuning.py": sha256_file(ROOT / "scripts" / "q2b_tuning.py"),
                            "scripts/q4e_validation_importance.py":
                                sha256_file(ROOT / "scripts" / "q4e_validation_importance.py"),
                            "ceng463/preprocess.py": sha256_file(ROOT / "ceng463" / "preprocess.py")},
        },
        "palette": "dataviz reference categorical slots 1-7 (light), fixed order, marker shape as secondary encoding",
        "n_checks": len(checks), "n_failed": 0,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                        "matplotlib": matplotlib.__version__},
    }
    (out_dir / "q5b_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    with pd.option_context("display.width", 200, "display.precision", 4):
        print("\n", scores.pivot(index="model", columns="level_pct", values="macro_f1").loc[MODEL_ORDER])
    print(f"\n{len(checks)} checks, 0 failed -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
