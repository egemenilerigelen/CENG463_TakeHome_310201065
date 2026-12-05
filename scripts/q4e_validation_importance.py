"""Q4(e) frozen models on the separate validation split: Macro-F1, Accuracy, fit / predict time,
built-in tree importance and validation permutation importance.

Frozen settings (read from the selection files and matched against the task table):
    decision_tree      q4b_selection.json          gini / max_depth=12 / min_samples_leaf=15 / ccp_alpha=0.0005
    random_forest      q4c_selection_frozen.json   n_estimators=100 / max_depth=12 / max_features=1.0
    adaboost           q4d_selection_frozen.json   n_estimators=200 / learning_rate=1.0
    gradient_boosting  q4d_selection_frozen.json   n_estimators=200 / learning_rate=0.1
    logreg             q2b_selected.json           C=0.1 / class_weight='balanced' (Q2 scaled pipeline)
Tree models use the `tree` preprocessing profile, LR the Q2 `scaled` pipeline; seed 463.

Rows. Only the 2,654 train and the 885 validation lines are parsed from the raw archive
(24 inputs + Target). From the membership file row_id/split/cv_fold are read for all rows,
Target only on train and validation lines. Final-test lines are never parsed. Every pipeline
is fit on the train rows only; validation rows are only predicted / permuted.

Timing (inside threadpool_limits(limits=1); RF n_jobs=1; data preloaded; pipelines built
before the timer; gc collected before and disabled during each timed call; warnings ignored
during timed calls and counted in a separate untimed fit):
    fit      5 fresh pipelines per model, wall clock of Pipeline.fit (perf_counter)
    predict  with each model's 5th fit: 5 warm-up rounds, then 30 timed Pipeline.predict calls
             on the same 885 validation rows in the same order
    The model order is rotated between repetitions. Raw times, median, Q1, Q3, IQR are saved.

Importance.
    built-in      feature_importances_ of the 4 tree models, each transformed column mapped to its
                  raw field through the fitted transformer (block order + learned one-hot
                  categories); one-hot columns of a field are summed.
    permutation   on the validation rows, one raw field at a time, the same 30 row permutations
                  (numpy default_rng(463)) for every model and field; clean Macro-F1 minus
                  permuted Macro-F1, negative values kept.

The final test (Q5) is out of scope. Settings are not changed after validation.

Usage: python scripts/q4e_validation_importance.py [--out-dir DIR]   (default: outputs/q4e)
Exit status 1 if any check fails.
"""
import argparse
import gc
import io
import json
import platform
import subprocess
import sys
import time
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
from ceng463 import data as D  # noqa: E402
from ceng463.preprocess import feature_blocks, make_preprocessor  # noqa: E402
from q2b_tuning import make_model as q2b_make_model  # noqa: E402

FEATURES = list(C.FEATURES_MAIN)
BLOCKS = feature_blocks(FEATURES)
CLASSES = list(C.CLASS_ORDER)
ALLOWED = set(FEATURES) | {C.TARGET}
SPLITS = C.SPLIT_DIR / "student_splits.csv"
OUT = C.OUT_DIR
MODELS = ["decision_tree", "random_forest", "adaboost", "gradient_boosting", "logreg"]
TREE_MODELS = MODELS[:4]
SOURCES = {"decision_tree": OUT / "q4b" / "q4b_selection.json",
           "random_forest": OUT / "q4c" / "q4c_selection_frozen.json",
           "adaboost": OUT / "q4d" / "q4d_selection_frozen.json",
           "gradient_boosting": OUT / "q4d" / "q4d_selection_frozen.json",
           "logreg": OUT / "q2b" / "q2b_selected.json"}
EXPECTED = {"decision_tree": {"criterion": "gini", "max_depth": 12, "min_samples_leaf": 15, "ccp_alpha": 0.0005},
            "random_forest": {"n_estimators": 100, "max_depth": 12, "max_features": 1.0},
            "adaboost": {"n_estimators": 200, "learning_rate": 1.0},
            "gradient_boosting": {"n_estimators": 200, "learning_rate": 0.1},
            "logreg": {"C": 0.1, "class_weight": "balanced"}}
Q2C_PRED = OUT / "q2c" / "q2c_predictions_logreg.csv"
Q4C_PRED = OUT / "q4c" / "q4c_validation_predictions.csv"
Q4A_VAL = OUT / "q4a" / "q4a_validation_scores.csv"
N_FIT_REPS, N_WARMUP, N_PRED_REPS, N_PERM = 5, 5, 30, 30
EXCLUDED = C.TIER_SEM2 + C.TIER_AMBIGUOUS + ["row_id", "split", "cv_fold"]

checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": str(detail)})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")


# ---- frozen settings --------------------------------------------------------------------------------
def load_frozen():
    rows, params = [], {}
    for m in MODELS:
        js = json.loads(SOURCES[m].read_text(encoding="utf-8"))
        if m == "logreg":
            s = js["selected"]["logreg"]
            p = {"C": s["C"], "class_weight": s["class_weight"]}
            cv = (s["macro_f1_mean"], s["macro_f1_sd_sample"], s["accuracy_mean"])
        else:
            s = js["selected"][m] if m in ("adaboost", "gradient_boosting") else js["selected"]
            p = {k: s[k] for k in EXPECTED[m]}
            cv = (s["cv_macro_f1_mean"], s["cv_macro_f1_sd"], s["cv_accuracy_mean"])
        params[m] = p
        rows.append({"model": m, "candidate_id": s["candidate_id"], "source_file": str(SOURCES[m].relative_to(ROOT)),
                     "source_sha256": D.sha256_file(SOURCES[m]), "params": json.dumps(p),
                     "matches_task_table": p == EXPECTED[m],
                     "cv_macro_f1_mean": cv[0], "cv_macro_f1_sd": cv[1], "cv_accuracy_mean": cv[2]})
    return params, pd.DataFrame(rows)


def make_model(m, p):
    if m == "logreg":
        return q2b_make_model({"family": "logreg", "C": p["C"], "class_weight": p["class_weight"]})
    if m == "decision_tree":
        clf = DecisionTreeClassifier(criterion=p["criterion"], max_depth=p["max_depth"],
                                     min_samples_leaf=p["min_samples_leaf"], ccp_alpha=p["ccp_alpha"],
                                     class_weight=None, random_state=C.SEED)
    elif m == "random_forest":
        clf = RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                     max_features=p["max_features"], bootstrap=True, max_samples=None,
                                     class_weight=None, n_jobs=1, random_state=C.SEED)
    elif m == "adaboost":
        clf = AdaBoostClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], random_state=C.SEED)
    else:
        clf = GradientBoostingClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                         random_state=C.SEED)
    return Pipeline([("prep", make_preprocessor("tree", FEATURES)), ("clf", clf)])


# ---- data: train + validation lines, allowed columns only --------------------------------------------
def read_raw():
    src = C.SOURCES["student"]
    path = C.RAW_DIR / src["zip_name"]
    digest = D.sha256_file(path)
    if digest != src["zip_sha256"]:
        raise ValueError(f"{path.name}: sha256 {digest} != pinned")
    with zipfile.ZipFile(path) as zf:
        return zf.read(src["member"]), digest


def parse_split(raw, mem, split):
    ids = np.sort(mem.loc[mem.split == split, "row_id"].to_numpy())
    keep = set(ids.tolist())
    df = pd.read_csv(io.BytesIO(raw), sep=";", encoding="utf-8-sig",
                     usecols=lambda col: col.strip() in ALLOWED,
                     skiprows=lambda i: i > 0 and (i - 1) not in keep)
    df.columns = [c.strip() for c in df.columns]
    if len(df) != len(ids):
        raise ValueError(f"{split}: parsed {len(df)} rows, expected {len(ids)}")
    df.insert(0, "row_id", ids)
    pos = set(np.flatnonzero(mem.split.to_numpy() == split))
    mlab = pd.read_csv(SPLITS, usecols=["row_id", "Target"], skiprows=lambda i: i > 0 and (i - 1) not in pos)
    return df.set_index("row_id", drop=False), mlab.set_index("row_id")["Target"]


def mode_min(s):
    return s.mode().min()


def prep_learned_from_train(prep, Xtr, scaled):
    num = prep.named_transformers_["num"]
    nom = prep.named_transformers_["nom"]
    binp = prep.named_transformers_["bin"].named_steps["impute"].statistics_
    med = Xtr[BLOCKS["numeric"]].median()
    ok = (np.allclose(num.named_steps["impute"].statistics_, med.to_numpy())
          and all(nom.named_steps["impute"].statistics_[i] == mode_min(Xtr[c]) for i, c in enumerate(BLOCKS["nominal"]))
          and all(np.array_equal(nom.named_steps["onehot"].categories_[i],
                                 np.sort(Xtr[c].fillna(mode_min(Xtr[c])).unique()))
                  for i, c in enumerate(BLOCKS["nominal"]))
          and all(binp[i] == mode_min(Xtr[c]) for i, c in enumerate(BLOCKS["binary"])))
    if scaled:
        sc = num.named_steps["scale"]
        imp = Xtr[BLOCKS["numeric"]].fillna(med)
        ok = ok and int(sc.n_samples_seen_) == len(Xtr) and np.allclose(sc.mean_, imp.mean().to_numpy()) \
            and np.allclose(sc.var_, imp.var(ddof=0).to_numpy())
    return bool(ok)


def raw_field_map(prep):
    """Raw field and category code of every transformed column, from block order and learned categories."""
    out = []
    for col in BLOCKS["numeric"]:
        out.append((col, None))
    for col, cats in zip(BLOCKS["nominal"], prep.named_transformers_["nom"].named_steps["onehot"].categories_):
        out.extend((col, int(c)) for c in cats)
    for col in BLOCKS["binary"]:
        out.append((col, None))
    return out


def aligned_proba(pipe, X):
    clf = pipe.named_steps["clf"]
    order = [list(clf.classes_).index(cl) for cl in CLASSES]
    return pipe.predict_proba(X)[:, order]


def macro_f1(y, p):
    return f1_score(y, p, labels=CLASSES, average="macro", zero_division=0)


def qstats(s):
    q1, med, q3 = np.percentile(s, [25, 50, 75])
    return {"n": len(s), "median": med, "q1": q1, "q3": q3, "iqr": q3 - q1, "min": float(np.min(s)),
            "max": float(np.max(s)), "mean": float(np.mean(s))}


def cpu_name():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                              timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=OUT / "q4e", help="output directory (default: outputs/q4e)")
    out = ap.parse_args().out_dir
    out.mkdir(parents=True, exist_ok=True)

    # ---- settings and data ------------------------------------------------------------------------------
    params, frozen = load_frozen()
    check("frozen settings read from the selection files == task table (5 models)", frozen.matches_task_table.all(),
          dict(zip(frozen.model, frozen.candidate_id)))
    mem = pd.read_csv(SPLITS, usecols=["row_id", "split", "cv_fold"])
    raw, raw_sha = read_raw()
    tr, tr_lab = parse_split(raw, mem, "train")
    va, va_lab = parse_split(raw, mem, "val")
    parsed = ["train", "val"]
    test_ids = set(mem.loc[mem.split == "test", "row_id"])
    check("raw archive hash pinned; one line per record (4,424 + header)", raw.count(b"\n") == 4425)
    check("train frame = 2,654 train rows, validation frame = 885 validation rows; disjoint; no test row; "
          "columns = 24 inputs + Target",
          len(tr) == 2654 and len(va) == 885 and set(tr.row_id) == set(mem.loc[mem.split == "train", "row_id"])
          and set(va.row_id) == set(mem.loc[mem.split == "val", "row_id"]) and not set(tr.row_id) & set(va.row_id)
          and not (set(tr.row_id) | set(va.row_id)) & test_ids
          and set(tr.columns) == set(va.columns) == ALLOWED | {"row_id"})
    check("raw labels == membership-file labels on the parsed train and validation lines",
          (tr_lab.reindex(tr.row_id).to_numpy() == tr[C.TARGET].to_numpy()).all()
          and (va_lab.reindex(va.row_id).to_numpy() == va[C.TARGET].to_numpy()).all())
    check("no excluded field (2nd semester, ambiguous-time, row_id, split, cv_fold, Target) is a model input",
          not (set(EXCLUDED) | {C.TARGET}) & set(FEATURES) and len(FEATURES) == 24
          and FEATURES == C.TIER_ENROLLMENT + C.TIER_SEM1)
    Xtr, ytr = tr[FEATURES], tr[C.TARGET]
    Xva, yva = va[FEATURES], va[C.TARGET].to_numpy()
    va_ids = va.row_id.to_numpy()

    # ---- untimed diagnostic fit per model: warning counts ------------------------------------------------
    warn_rows = []
    for m in MODELS:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            p = make_model(m, params[m]).fit(Xtr, ytr)
            p.predict(Xva)
        warn_rows.append({"model": m, "n_warnings_untimed_fit_predict": len(w),
                          "categories": "; ".join(sorted({f"{x.category.__name__}: {str(x.message)[:70]}" for x in w}))})
    warn_df = pd.DataFrame(warn_rows)

    # ---- timing ---------------------------------------------------------------------------------------------
    timing, fitted, rep_preds = [], {}, {m: [] for m in MODELS}

    def order(r):
        return MODELS[r % len(MODELS):] + MODELS[:r % len(MODELS)]

    with threadpool_limits(limits=1):
        tp_inside = threadpool_info()
        for r in range(N_FIT_REPS):
            for pos, m in enumerate(order(r)):
                pipe = make_model(m, params[m])                 # built outside the timer
                gc.collect()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gc.disable()
                    t0 = time.perf_counter()
                    pipe.fit(Xtr, ytr)
                    t1 = time.perf_counter()
                    gc.enable()
                    pr, P = pipe.predict(Xva), aligned_proba(pipe, Xva)   # untimed, for the repeat check
                timing.append({"phase": "fit", "rep": r, "position": pos, "model": m, "seconds": t1 - t0,
                               "n_rows": len(Xtr)})
                rep_preds[m].append((pr, P))
                fitted[m] = pipe                                # the 5th fit is kept
        for phase, nrep in (("predict_warmup", N_WARMUP), ("predict", N_PRED_REPS)):
            for r in range(nrep):
                for pos, m in enumerate(order(r)):
                    pipe = fitted[m]
                    gc.collect()
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        gc.disable()
                        t0 = time.perf_counter()
                        pipe.predict(Xva)
                        t1 = time.perf_counter()
                        gc.enable()
                    timing.append({"phase": phase, "rep": r, "position": pos, "model": m, "seconds": t1 - t0,
                                   "n_rows": len(Xva)})
        tim = pd.DataFrame(timing)

        # ---- performance with the 5th fit ------------------------------------------------------------------
        preds, perf, cls_rows, cm_rows = [], [], [], []
        clean = {}
        for m in MODELS:
            pipe = fitted[m]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pe = pipe.predict(Xva)
                P = aligned_proba(pipe, Xva)
            clean[m] = pe
            preds.append(pd.DataFrame({"model": m, "row_id": va_ids, "y_true": yva, "y_pred": pe,
                                       **{f"p_{cl}": P[:, j] for j, cl in enumerate(CLASSES)}}))
            pr_, rc_, f1_, sup_ = precision_recall_fscore_support(yva, pe, labels=CLASSES, zero_division=0)
            perf.append({"model": m, "n_fit": len(Xtr), "n_eval": len(Xva), "val_macro_f1": macro_f1(yva, pe),
                         "val_accuracy": accuracy_score(yva, pe), **{f"f1_{cl}": f1_[j] for j, cl in enumerate(CLASSES)},
                         "prep_learned_from_train_rows": prep_learned_from_train(pipe.named_steps["prep"], Xtr,
                                                                                 m == "logreg"),
                         "proba_rows_sum_to_1": bool(np.allclose(P.sum(1), 1)),
                         "pred_equals_argmax_proba": bool(np.array_equal(np.array(CLASSES)[P.argmax(1)], pe)),
                         "n_model_columns": int(pipe.named_steps["clf"].n_features_in_)})
            for j, cl in enumerate(CLASSES):
                cls_rows.append({"model": m, "class": cl, "precision": pr_[j], "recall": rc_[j], "f1": f1_[j],
                                 "support": int(sup_[j]), "n_predicted": int((pe == cl).sum())})
            cm = confusion_matrix(yva, pe, labels=CLASSES)
            for i, t in enumerate(CLASSES):
                for j, p_ in enumerate(CLASSES):
                    cm_rows.append({"model": m, "true": t, "pred": p_, "count": int(cm[i, j])})
        pred_df = pd.concat(preds)
        perf_df = pd.DataFrame(perf)
        cls_df, cm_df = pd.DataFrame(cls_rows), pd.DataFrame(cm_rows)

        # ---- permutation importance on validation ------------------------------------------------------------
        rng = np.random.default_rng(C.SEED)
        perms = [rng.permutation(len(Xva)) for _ in range(N_PERM)]
        perm_rows = []
        for m in MODELS:
            pipe = fitted[m]
            base = macro_f1(yva, clean[m])
            base_acc = accuracy_score(yva, clean[m])
            for field in FEATURES:
                col = Xva[field].to_numpy()
                for r, idx in enumerate(perms):
                    Xp = Xva.copy()
                    Xp[field] = col[idx]
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pp = pipe.predict(Xp)
                    perm_rows.append({"model": m, "field": field, "rep": r, "clean_macro_f1": base,
                                      "permuted_macro_f1": macro_f1(yva, pp),
                                      "drop_macro_f1": base - macro_f1(yva, pp),
                                      "drop_accuracy": base_acc - accuracy_score(yva, pp),
                                      "n_pred_changed": int((pp != clean[m]).sum())})
            print(f"permutation done: {m}")
    perm_df = pd.DataFrame(perm_rows)

    # ---- repeat / reference checks ---------------------------------------------------------------------------
    check("5 timed fits per model give identical validation classes and probabilities (deterministic refits)",
          all(all(np.array_equal(a[0], rep_preds[m][0][0]) and np.array_equal(a[1], rep_preds[m][0][1])
                  for a in rep_preds[m]) for m in MODELS))
    check("every pipeline: preprocessing learned from the 2,654 train rows (LR scaler incl.); probabilities sum to 1; "
          "prediction == argmax probability",
          perf_df.prep_learned_from_train_rows.all() and perf_df.proba_rows_sum_to_1.all()
          and perf_df.pred_equals_argmax_proba.all())
    pc = [f"p_{cl}" for cl in CLASSES]
    q2c = pd.read_csv(Q2C_PRED, float_precision="round_trip").sort_values("row_id")
    lv = pred_df[pred_df.model == "logreg"].sort_values("row_id")
    lr_dp = float(np.abs(lv[pc].to_numpy() - q2c[pc].to_numpy()).max())
    check("LR validation classes == Q2(c); probabilities within 1e-12",
          np.array_equal(lv.row_id, q2c.row_id) and (lv.y_pred.to_numpy() == q2c.y_pred.to_numpy()).all()
          and (lv.y_true.to_numpy() == q2c.y_true.to_numpy()).all() and lr_dp <= 1e-12, f"max |dp|={lr_dp:.2e}")
    q4c = pd.read_csv(Q4C_PRED, float_precision="round_trip")
    q4c = q4c[q4c.candidate_id == "rf_n100_d12_mf1.0"].sort_values("row_id")
    rv = pred_df[pred_df.model == "random_forest"].sort_values("row_id")
    check("RF validation classes and probabilities == Q4(c) selected forest (exact)",
          np.array_equal(rv.row_id, q4c.row_id) and (rv.y_pred.to_numpy() == q4c.y_pred.to_numpy()).all()
          and np.array_equal(rv[pc].to_numpy(), q4c[pc].to_numpy()))

    # ---- built-in importance -> raw fields -------------------------------------------------------------------
    imp_rows = []
    for m in TREE_MODELS:
        prep, clf = fitted[m].named_steps["prep"], fitted[m].named_steps["clf"]
        names = prep.get_feature_names_out()
        fmap = raw_field_map(prep)
        fi = clf.feature_importances_
        for j, ((field, code), nm) in enumerate(zip(fmap, names)):
            imp_rows.append({"model": m, "column_index": j, "transformed_name": nm, "raw_field": field,
                             "category_code": code, "importance": float(fi[j]),
                             "name_consistent": nm.split("__", 1)[1].startswith(field)})
    imp_t = pd.DataFrame(imp_rows)
    width_ok = all(len(imp_t[imp_t.model == m]) == fitted[m].named_steps["clf"].n_features_in_ for m in TREE_MODELS)
    imp_raw = (imp_t.groupby(["model", "raw_field"], sort=False)
               .agg(builtin_importance=("importance", "sum"), n_transformed_columns=("importance", "size"))
               .reset_index().rename(columns={"raw_field": "field"}))
    sums = imp_t.groupby("model").importance.sum()
    raw_sums = imp_raw.groupby("model").builtin_importance.sum()
    check("built-in importance: every transformed column mapped to one raw field via learned categories; "
          "24 fields per model; sums preserved",
          width_ok and imp_t.name_consistent.all() and imp_raw.groupby("model").size().eq(24).all()
          and set(imp_raw.field) == set(FEATURES) and np.allclose(sums, raw_sums, atol=1e-12)
          and np.allclose(sums, 1.0, atol=1e-9), dict(sums.round(12)))

    # field descriptors (train rows only): distinct values, one-hot width
    desc = pd.DataFrame({"field": FEATURES,
                         "block": [next(b for b, cols in BLOCKS.items() if f in cols) for f in FEATURES],
                         "n_distinct_train": [int(Xtr[f].nunique()) for f in FEATURES]})

    # ---- permutation summary and comparison ------------------------------------------------------------------
    perm_sum = (perm_df.groupby(["model", "field"], sort=False)
                .agg(clean_macro_f1=("clean_macro_f1", "first"), perm_drop_mean=("drop_macro_f1", "mean"),
                     perm_drop_sd=("drop_macro_f1", lambda s: s.std(ddof=1)),
                     perm_drop_min=("drop_macro_f1", "min"), perm_drop_max=("drop_macro_f1", "max"),
                     reps_negative=("drop_macro_f1", lambda s: int((s < 0).sum())),
                     reps_zero=("drop_macro_f1", lambda s: int((s == 0).sum())),
                     acc_drop_mean=("drop_accuracy", "mean"), mean_pred_changed=("n_pred_changed", "mean"))
                .reset_index())
    perm_sum["perm_rank"] = perm_sum.groupby("model").perm_drop_mean.rank(ascending=False, method="min").astype(int)
    comp = perm_sum.merge(imp_raw, on=["model", "field"], how="left").merge(desc, on="field", how="left")
    comp["builtin_rank"] = comp.groupby("model").builtin_importance.rank(ascending=False, method="min")
    agree = []
    for m in TREE_MODELS:
        c = comp[comp.model == m]
        top_b = c.nsmallest(5, "builtin_rank").field.tolist()
        top_p = c.nsmallest(5, "perm_rank").field.tolist()
        agree.append({"model": m, "spearman_builtin_vs_perm": float(c.builtin_importance.corr(c.perm_drop_mean,
                                                                                              method="spearman")),
                      "top5_overlap": len(set(top_b) & set(top_p)), "top5_builtin": "; ".join(top_b),
                      "top5_permutation": "; ".join(top_p),
                      "fields_builtin_ge_0.01_perm_le_0": "; ".join(
                          c[(c.builtin_importance >= 0.01) & (c.perm_drop_mean <= 0)].field)})
    agree = pd.DataFrame(agree)
    sem1_corr = Xtr[C.TIER_SEM1].corr(method="spearman")

    # ---- permutation checks ------------------------------------------------------------------------------------
    check("permutations: 30 distinct non-identity permutations of the 885 validation positions (default_rng(463)), "
          "shared by all 5 models x 24 fields",
          len(perms) == 30 and all(np.array_equal(np.sort(p), np.arange(885)) for p in perms)
          and len({p.tobytes() for p in perms}) == 30 and not any(np.array_equal(p, np.arange(885)) for p in perms)
          and len(perm_df) == 5 * 24 * 30 and perm_df.groupby(["model", "field"]).rep.nunique().eq(30).all())
    check("permutation clean score == validation Macro-F1 of the same fit",
          np.allclose(perm_sum.groupby("model").clean_macro_f1.first().reindex(MODELS).to_numpy(),
                      perf_df.set_index("model").val_macro_f1.reindex(MODELS).to_numpy(), atol=0))

    # ---- timing summary and checks -----------------------------------------------------------------------------
    tsum = []
    for (ph, m), g in tim[tim.phase != "predict_warmup"].groupby(["phase", "model"], sort=False):
        s = qstats(g.seconds.to_numpy())
        tsum.append({"phase": ph, "model": m, **{f"{k}_s" if k != "n" else k: v for k, v in s.items()},
                     "median_ms": s["median"] * 1e3, "iqr_ms": s["iqr"] * 1e3,
                     "median_us_per_row": s["median"] * 1e6 / g.n_rows.iloc[0]})
    tsum = pd.DataFrame(tsum)
    pos_ok = (tim[tim.phase == "fit"].groupby(["model", "position"]).size().eq(1).all()
              and tim[tim.phase == "predict"].groupby(["model", "position"]).size().eq(N_PRED_REPS // 5).all())
    tp_one = all(lib.get("num_threads") == 1 for lib in tp_inside)
    check("timing: 5 fits x 5 models, 5 warm-up + 30 timed predicts x 5 models; each model in each order position "
          "equally often; thread pools limited to 1 inside the timed block",
          (tim.phase == "fit").sum() == 25 and (tim.phase == "predict_warmup").sum() == 25
          and (tim.phase == "predict").sum() == 150 and pos_ok and tp_one,
          f"{len(tp_inside)} thread pools")

    # ---- write -------------------------------------------------------------------------------------------------
    frozen.to_csv(out / "q4e_frozen_settings.csv", index=False)
    pred_df.to_csv(out / "q4e_validation_predictions.csv", index=False, float_format="%.17g")
    tim.to_csv(out / "q4e_timing_raw.csv", index=False, float_format="%.9g")
    tsum.to_csv(out / "q4e_timing_summary.csv", index=False, float_format="%.9g")
    imp_t.to_csv(out / "q4e_tree_importance_transformed.csv", index=False)
    pd.DataFrame([{"rep": r, "position": i, "source_position": int(j), "source_row_id": int(va_ids[j])}
                  for r, p in enumerate(perms) for i, j in enumerate(p)]).to_csv(out / "q4e_permutation_indices.csv",
                                                                                  index=False)
    perm_df.to_csv(out / "q4e_permutation_repeats.csv", index=False)
    comp.to_csv(out / "q4e_importance_comparison.csv", index=False)
    agree.to_csv(out / "q4e_importance_rank_agreement.csv", index=False)
    sem1_corr.to_csv(out / "q4e_sem1_spearman_train.csv")
    warn_df.to_csv(out / "q4e_warnings.csv", index=False)

    # scores recomputed from the saved prediction file
    vp = pd.read_csv(out / "q4e_validation_predictions.csv", float_precision="round_trip")
    rows = []
    for m in MODELS:
        g = vp[vp.model == m]
        f1c = f1_score(g.y_true, g.y_pred, labels=CLASSES, average=None, zero_division=0)
        rows.append({"model": m, "val_macro_f1": macro_f1(g.y_true, g.y_pred), "val_accuracy": accuracy_score(g.y_true,
                                                                                                             g.y_pred),
                     **{f"f1_{cl}": f1c[j] for j, cl in enumerate(CLASSES)}})
    re_scores = pd.DataFrame(rows).set_index("model")
    pi = perf_df.set_index("model")
    cmr = vp.groupby(["model", "y_true", "y_pred"]).size()
    check("validation file: 885 rows per model, same row_ids and y_true as the split; scores, class F1 and "
          "confusion matrices recomputed from it",
          vp.groupby("model").size().eq(885).all() and all(set(vp[vp.model == m].row_id) == set(va_ids) for m in MODELS)
          and (vp.groupby("model").y_true.apply(lambda s: (s.to_numpy() == yva).all())).all()
          and np.allclose(re_scores.loc[MODELS].to_numpy(),
                          pi.loc[MODELS, ["val_macro_f1", "val_accuracy"] + [f"f1_{c}" for c in CLASSES]].to_numpy(),
                          atol=1e-12)
          and all(cmr.get((r.model, r.true, r.pred), 0) == r["count"] for _, r in cm_df.iterrows())
          and cm_df.groupby("model")["count"].sum().eq(885).all())
    rs = perm_df.groupby(["model", "field"]).drop_macro_f1.agg(["mean", lambda s: s.std(ddof=1)])
    rs.columns = ["m", "s"]
    ps = perm_sum.set_index(["model", "field"])
    check("permutation summary mean / sample SD reproduce from the repeat table; negative drops kept",
          np.allclose(rs.loc[ps.index, "m"], ps.perm_drop_mean) and np.allclose(rs.loc[ps.index, "s"], ps.perm_drop_sd),
          f"{int((perm_df.drop_macro_f1 < 0).sum())} negative repeat drops kept")
    check("final-test lines never parsed; only train and val lines parsed",
          parsed == ["train", "val"] and not (set(tr.row_id) | set(va.row_id)) & test_ids)

    perf_df = perf_df.merge(frozen[["model", "candidate_id", "params", "cv_macro_f1_mean", "cv_macro_f1_sd",
                                    "cv_accuracy_mean"]], on="model")
    perf_df.to_csv(out / "q4e_validation_scores.csv", index=False)
    cls_df.to_csv(out / "q4e_class_scores.csv", index=False)
    cm_df.to_csv(out / "q4e_confusion_matrices.csv", index=False)
    ft = tsum[tsum.phase == "fit"].set_index("model")
    pt = tsum[tsum.phase == "predict"].set_index("model")
    summary = perf_df[["model", "candidate_id", "params", "cv_macro_f1_mean", "cv_macro_f1_sd", "val_macro_f1",
                       "val_accuracy"] + [f"f1_{c}" for c in CLASSES]].copy()
    summary["fit_median_s"] = summary.model.map(ft.median_s)
    summary["fit_iqr_s"] = summary.model.map(ft.iqr_s)
    summary["predict885_median_ms"] = summary.model.map(pt.median_ms)
    summary["predict885_iqr_ms"] = summary.model.map(pt.iqr_ms)
    summary.to_csv(out / "q4e_summary.csv", index=False, float_format="%.9g")
    q4a = pd.read_csv(Q4A_VAL).rename(columns={"model": "q4a_model"})
    q4a["model"] = q4a.q4a_model.replace({"logreg_ref": "logreg"})
    ref = q4a.merge(perf_df[["model", "candidate_id", "val_macro_f1", "val_accuracy"]], on="model", how="left",
                    suffixes=("_q4a_default", "_q4e_frozen"))
    ref.to_csv(out / "q4e_q4a_reference.csv", index=False)

    n_fail = sum(not c["pass"] for c in checks)
    report = {
        "question": "Q4(e) frozen models on the separate validation split: scores, time, importance",
        "command": "python scripts/q4e_validation_importance.py" + ("" if out == OUT / "q4e" else f" --out-dir {out}"),
        "frozen_settings": frozen.to_dict("records"),
        "rows": {"fit": "2,654 train rows", "evaluate": "885 validation rows", "parsed_splits": parsed,
                 "final_test": "not parsed"},
        "timing_protocol": {"threadpool_limits": 1, "rf_n_jobs": 1, "fit_reps": N_FIT_REPS, "predict_warmup": N_WARMUP,
                            "predict_reps": N_PRED_REPS, "clock": "time.perf_counter (wall clock)",
                            "order": "model order rotated by one position per repetition",
                            "excluded": "file reading, pipeline construction, metric computation",
                            "gc": "gc.collect() before, gc.disable() during each timed call",
                            "warnings": "ignored during timed calls; counted in an untimed fit (q4e_warnings.csv)"},
        "permutation": {"seed": C.SEED, "n_repeats": N_PERM, "generator": "numpy.random.default_rng(463).permutation(885)",
                        "unit": "one raw field at a time (all its one-hot columns move together)",
                        "score": "clean validation Macro-F1 minus permuted Macro-F1; negatives kept"},
        "n_checks": len(checks), "n_failed": n_fail,
        "inputs_sha256": {"raw_zip": raw_sha, "student_splits.csv": D.sha256_file(SPLITS),
                          "q2c_predictions_logreg.csv": D.sha256_file(Q2C_PRED),
                          "q4c_validation_predictions.csv": D.sha256_file(Q4C_PRED)},
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu": cpu_name(),
                        "machine": platform.machine(), "sklearn": sklearn.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__,
                        "threadpools_inside_timing": [{k: lib.get(k) for k in ("user_api", "internal_api", "num_threads",
                                                                                "version")} for lib in tp_inside]},
    }
    with open(out / "q4e_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    pd.DataFrame(checks).to_csv(out / "q4e_checks.csv", index=False)

    pd.set_option("display.width", 250)
    print("\nSummary:\n", summary.drop(columns=["params"]).round(4).to_string(index=False))
    print("\nTiming:\n", tsum[["phase", "model", "median_s", "q1_s", "q3_s", "iqr_s"]].round(5).to_string(index=False))
    print("\nRank agreement:\n", agree.to_string(index=False))
    for m in MODELS:
        c = comp[comp.model == m].sort_values("perm_rank").head(8)
        print(f"\n{m}:\n", c[["field", "perm_drop_mean", "perm_drop_sd", "reps_negative", "builtin_importance",
                                "builtin_rank", "n_transformed_columns", "n_distinct_train"]].round(4).to_string(index=False))
    print("\nWarnings:\n", warn_df.to_string(index=False))
    print(f"\n{len(checks) - n_fail}/{len(checks)} checks passed")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
