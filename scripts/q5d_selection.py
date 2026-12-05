"""Q5(d) multi-criteria selection of the seven frozen finalists with weight sensitivity (task 24).

Criteria (direction: higher score = better)
    clean performance   Q5(b) level-0 validation Macro-F1                      min-max over the 7 candidates
    robustness          mean of Q5(b) 10 % / 25 % / 50 % validation Macro-F1    min-max over the 7 candidates
    interpretability    fixed ordinal rubric (LR, DT 1.00; GNB 0.75; k-NN 0.50; RF, AdaBoost, GB 0.25)
    cost                mean of fit score and predict score; each = inverse min-max of log(median seconds)
    complexity          1 - 0.5 * custom_transform - 0.5 * stores_training_samples_at_predict
                        (both indicators read from the fitted pipeline objects)
    A quantitative column whose seven values are all equal gives every candidate 0.5.

Weights (clean / robustness / interpretability / cost / complexity), baseline 40/25/15/10/10, four named
scenarios, and +-10 percentage points on each criterion of the baseline with the other weights rescaled in
proportion. Tie rule: totals within 1e-12 -> higher clean Macro-F1, then lower median predict time, then
alphabetical candidate_id. The Q5(c) LR - GB interval is a note on the clean-performance column only.

Timing (same run, same environment, Q4(e) protocol): threadpool_limits(1); per model 5 independent pipeline
fits on the 2,654 clean train rows; with the 5th fit, 5 warm-up and 30 timed predict calls on the same 885
clean validation rows; model order rotated by one position per repetition; data loading and pipeline
construction outside the timer; preprocessing fit/transform inside; gc collected before and disabled during
each timed call; warnings ignored during timed calls. Raw times, median and IQR are saved.

Data boundary: membership row_id/split/cv_fold for all rows (text before the third comma); raw archive
(hash pinned) parsed only on train and validation lines, 24 allowed inputs + Target (q4e parse_split, which
reads the membership Target only on those lines); test row_ids only for the disjointness check.

Checks (stop with candidate and file): Q5(a) manifest ids/settings == task table and selection hashes;
Q5(b) score table recomputed from Q5(b) predictions; Q5(c) note values; every timed fit gives the same clean
predictions and the kept fit equals the Q5(b) level-0 predictions row by row; weights sum to 1; the ranking is
recomputed from the saved timing file.

Usage:
    python scripts/q5d_selection.py [--out-dir DIR] [--source-dir DIR]     full run (fits, timing, scoring)
    python scripts/q5d_selection.py --from-timing DIR --out-dir DIR2        scoring only, from DIR's saved
                                                                            timings; compares with DIR's tables
"""
import argparse
import filecmp
import functools
import gc
import hashlib
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
import q4e_validation_importance as Q4E  # noqa: E402  (raw reader, parser, tree constructors, cpu name)
import q5b_robustness as Q5B  # noqa: E402  (build(): Q2/Q4 constructors; prep_from_train())

CLASSES = list(C.CLASS_ORDER)
FEATURES = list(C.FEATURES_MAIN)
N_TRAIN, N_VAL, TOL = 2654, 885, 1e-12
N_FIT, N_WARM, N_PRED = 5, 5, 30
MODELS = ["logreg", "gnb", "knn", "decision_tree", "random_forest", "adaboost", "gradient_boosting"]
EXPECTED = {"logreg": ("lr_C0.1_cwbalanced", {"C": 0.1, "class_weight": "balanced"}),
            "gnb": ("gnb_vs1e-03_raw", {"var_smoothing": 0.001, "representation": "raw"}),
            "knn": ("knn_k9_uniform_b0.5", {"n_neighbors": 9, "weights": "uniform", "block_weight": 0.5}),
            "decision_tree": ("dt_gini_d12_leaf15_ccp0.0005", {"criterion": "gini", "max_depth": 12,
                                                               "min_samples_leaf": 15, "ccp_alpha": 0.0005}),
            "random_forest": ("rf_n100_d12_mf1.0", {"n_estimators": 100, "max_depth": 12, "max_features": 1.0}),
            "adaboost": ("ada_n200_lr1", {"n_estimators": 200, "learning_rate": 1.0}),
            "gradient_boosting": ("gb_n200_lr0.1", {"n_estimators": 200, "learning_rate": 0.1})}
CRITERIA = ["clean", "robustness", "interpretability", "cost", "complexity"]
INTERPRETABILITY = {
    "logreg": (1.00, "A prediction is traced through the linear logit contributions (coefficient x transformed value) of each class."),
    "decision_tree": (1.00, "A prediction is traced along one root-to-leaf decision path of the single tree."),
    "gnb": (0.75, "A prediction decomposes into class-specific Gaussian log-likelihood terms of the 10 inputs plus the class prior."),
    "knn": (0.50, "A prediction is explained locally by the 9 neighbours and their votes in the transformed, block-weighted space."),
    "random_forest": (0.25, "The class probability averages 100 deep trees, so no single path or term explains it."),
    "adaboost": (0.25, "The decision is a weighted vote of 200 stumps combined across boosting stages."),
    "gradient_boosting": (0.25, "The decision sums 600 regression trees (200 stages x 3 classes) into class logits."),
}
SCENARIOS = [("baseline", [0.40, 0.25, 0.15, 0.10, 0.10]),
             ("performance_priority", [0.60, 0.15, 0.10, 0.10, 0.05]),
             ("robustness_priority", [0.25, 0.45, 0.10, 0.10, 0.10]),
             ("cost_priority", [0.25, 0.20, 0.10, 0.35, 0.10]),
             ("interpretability_priority", [0.25, 0.20, 0.35, 0.10, 0.10])]
Q5C_NOTE = {"diff": 0.0271, "ci": (-0.0060, 0.0600)}
SRC = C.OUT_DIR
SPLITS = C.SPLIT_DIR / "student_splits.csv"
DEFAULT_OUT = C.OUT_DIR / "q5d"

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


def paths():
    return {"q5a_manifest": SRC / "q5a" / "q5a_candidate_manifest.json",
            "q5b_scores": SRC / "q5b" / "q5b_scores.csv",
            "q5b_predictions": SRC / "q5b" / "q5b_predictions.csv",
            "q5c_summary": SRC / "q5c" / "q5c_summary.json"}


# ---- sources -----------------------------------------------------------------------------------------------
def load_sources():
    P = paths()
    man = json.loads(P["q5a_manifest"].read_text())
    cands = {c["model"]: c for c in man["candidates"]}
    src = rel(P["q5a_manifest"])
    check("q5a manifest: exactly the seven finalists", sorted(cands) == sorted(MODELS), sorted(cands), source=src)
    for m in MODELS:
        cid, par = EXPECTED[m]
        c = cands[m]
        same = c["candidate_id"] == cid and all(
            (float(c["params"][k]) == float(v)) if isinstance(v, (int, float)) else c["params"][k] == v
            for k, v in par.items())
        check("q5a manifest: candidate id and frozen settings == task table", same, c["candidate_id"], cid, src)
        sel = c["sources"]["selection"]
        got = sha256_file(ROOT / sel["path"])
        check("q5a manifest: selection file SHA-256 unchanged", got == sel["sha256"], got[:16], cid, sel["path"])

    sc = pd.read_csv(P["q5b_scores"])
    pr = pd.read_csv(P["q5b_predictions"])
    s_src, p_src = rel(P["q5b_scores"]), rel(P["q5b_predictions"])
    for m in MODELS:
        cid = EXPECTED[m][0]
        s = sc[sc.candidate_id == cid].sort_values("level_pct")
        check("q5b scores: levels 0/10/25/50 present once", s.level_pct.tolist() == [0, 10, 25, 50],
              s.level_pct.tolist(), cid, s_src)
        for lv in (0, 10, 25, 50):
            p = pr[(pr.candidate_id == cid) & (pr.level_pct == lv)]
            f1 = f1_score(p.y_true, p.y_pred, labels=CLASSES, average="macro", zero_division=0) if len(p) else np.nan
            d = abs(f1 - s.loc[s.level_pct == lv, "macro_f1"].iloc[0])
            check(f"q5b scores: level {lv}% Macro-F1 recomputed from Q5(b) predictions",
                  len(p) == N_VAL and p.row_id.is_unique and d <= TOL, f"rows={len(p)} |d|={d:.1e}", cid,
                  f"{s_src} / {p_src}")
    q5c = json.loads(P["q5c_summary"].read_text())
    obs, ci = q5c["observed"]["diff_lr_minus_gb"], q5c["bootstrap"]["ci95_diff"]
    check("q5c summary: LR - GB note values (+0.0271, [-0.0060, +0.0600])",
          q5c["pair"]["model_a"] == "lr_C0.1_cwbalanced" and q5c["pair"]["model_b"] == "gb_n200_lr0.1"
          and round(obs, 4) == Q5C_NOTE["diff"] and (round(ci[0], 4), round(ci[1], 4)) == Q5C_NOTE["ci"],
          f"{obs:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]", "lr_C0.1_cwbalanced|gb_n200_lr0.1", rel(P["q5c_summary"]))
    return cands, sc, pr, q5c


def read_membership():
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
    check("membership: row_id unique", mem.row_id.is_unique, int(mem.row_id.duplicated().sum()), "membership",
          rel(SPLITS))
    return mem


def complexity_indicators(pipe):
    custom = [name for name, step in pipe.steps if isinstance(step, FunctionTransformer)]
    clf = pipe.steps[-1][1]
    stores = isinstance(clf, KNeighborsClassifier) and hasattr(clf, "_fit_X")
    stored = int(clf._fit_X.shape[0]) if stores else 0
    return {"custom_transform": int(bool(custom)),
            "custom_transform_evidence": ";".join(f"{n}=FunctionTransformer" for n in custom) or "none",
            "stores_training_samples": int(stores),
            "stores_training_samples_evidence": (f"{type(clf).__name__}._fit_X holds {stored} rows"
                                                 if stores else f"{type(clf).__name__}: no training rows kept"),
            "pipeline_steps": " > ".join(f"{n}:{type(s).__name__}" for n, s in pipe.steps)}


# ---- timing run --------------------------------------------------------------------------------------------
def timing_run(out_dir, cands, pr):
    mem = read_membership()
    train_ids = np.sort(mem.row_id[mem.split == "train"].to_numpy())
    val_ids = np.sort(mem.row_id[mem.split == "val"].to_numpy())
    test_ids = set(mem.row_id[mem.split == "test"])
    check("membership: 2,654 train / 885 validation; disjoint from each other and from test",
          len(train_ids) == N_TRAIN and len(val_ids) == N_VAL and not set(train_ids) & set(val_ids)
          and not (set(train_ids) | set(val_ids)) & test_ids, f"test ids={len(test_ids)} (disjointness only)",
          "membership", rel(SPLITS))
    raw, raw_sha = Q4E.read_raw()
    tr, tr_lab = Q4E.parse_split(raw, mem, "train")
    va, va_lab = Q4E.parse_split(raw, mem, "val")
    del raw
    check("raw parse: train and validation lines only, 24 inputs + Target",
          np.array_equal(tr.row_id.to_numpy(), train_ids) and np.array_equal(va.row_id.to_numpy(), val_ids)
          and set(tr.columns) == set(va.columns) == set(FEATURES) | {C.TARGET, "row_id"},
          f"train={len(tr)} val={len(va)}", source="data/raw/" + C.SOURCES["student"]["zip_name"])
    check("raw labels == membership labels on train and validation lines",
          (tr_lab.reindex(tr.row_id).to_numpy() == tr[C.TARGET].to_numpy()).all()
          and (va_lab.reindex(va.row_id).to_numpy() == va[C.TARGET].to_numpy()).all(), "", "membership", rel(SPLITS))
    Xtr, ytr = tr[FEATURES], tr[C.TARGET]
    Xva, yva = va[FEATURES], va[C.TARGET].to_numpy()

    # untimed warning count
    warn_rows = []
    for m in MODELS:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            Q5B.build(m, cands[m]["params"]).fit(Xtr, ytr).predict(Xva)
        warn_rows.append({"model": m, "n_warnings_untimed_fit_predict": len(w),
                          "kinds": "; ".join(sorted({f"{x.category.__name__}: {str(x.message)[:60]}" for x in w}))})

    def order(r):
        return MODELS[r % len(MODELS):] + MODELS[:r % len(MODELS)]

    timing, fitted, fit_preds = [], {}, {m: [] for m in MODELS}
    with threadpool_limits(limits=1):
        tp_inside = threadpool_info()
        for r in range(N_FIT):
            for pos, m in enumerate(order(r)):
                pipe = Q5B.build(m, cands[m]["params"])          # constructed outside the timer
                gc.collect()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gc.disable()
                    t0 = time.perf_counter()
                    pipe.fit(Xtr, ytr)
                    t1 = time.perf_counter()
                    gc.enable()
                    fit_preds[m].append(pipe.predict(Xva))       # untimed, for the consistency check
                timing.append({"phase": "fit", "rep": r, "position": pos, "model": m,
                               "candidate_id": cands[m]["candidate_id"], "seconds": t1 - t0, "n_rows": len(Xtr)})
                fitted[m] = pipe                                 # the 5th (last) fit is kept
        for phase, nrep in (("predict_warmup", N_WARM), ("predict", N_PRED)):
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
                    timing.append({"phase": phase, "rep": r, "position": pos, "model": m,
                                   "candidate_id": cands[m]["candidate_id"], "seconds": t1 - t0, "n_rows": len(Xva)})
    tim = pd.DataFrame(timing)
    pos_ok = (tim[tim.phase == "fit"].groupby(["model", "position"]).size().le(1).all()
              and tim[tim.phase == "predict"].groupby("model").position.nunique().eq(len(MODELS)).all())
    check("timing: 5 fits, 5 warm-up and 30 timed predicts per model; order rotated; thread pools limited to 1",
          (tim.phase == "fit").sum() == N_FIT * 7 and (tim.phase == "predict_warmup").sum() == N_WARM * 7
          and (tim.phase == "predict").sum() == N_PRED * 7 and pos_ok
          and all(lib.get("num_threads") == 1 for lib in tp_inside), f"{len(tp_inside)} thread pools")

    q5b0 = pr[pr.level_pct == 0]
    p_src = rel(paths()["q5b_predictions"])
    ind_rows, fit_rows = [], []
    for m in MODELS:
        cid = cands[m]["candidate_id"]
        pipe = fitted[m]
        check("fit: 2,654 train rows, 24 inputs, preprocessing learned from train rows",
              np.array_equal(Xtr.index.to_numpy(), train_ids) and pipe.n_features_in_ == 24
              and Q5B.prep_from_train(m, pipe, Xtr), "", cid)
        same_fits = all(np.array_equal(fit_preds[m][0], p) for p in fit_preds[m])
        check("fit: the 5 timed fits give identical clean validation predictions", same_fits, "", cid)
        ref = q5b0[q5b0.candidate_id == cid].sort_values("row_id")
        mine = fit_preds[m][-1]
        ok_ids = np.array_equal(ref.row_id.to_numpy(), val_ids) and (ref.y_true.to_numpy() == yva).all()
        check("clean predictions: same 885 row_ids and y_true as Q5(b) level 0", ok_ids, f"rows={len(ref)}", cid, p_src)
        n_mis = int((ref.y_pred.to_numpy() != mine).sum())
        check("clean predictions: kept fit == Q5(b) level-0 predictions row by row", n_mis == 0,
              f"mismatches={n_mis}", cid, p_src)
        ind_rows.append({"model": m, "candidate_id": cid, **complexity_indicators(pipe)})
    env = {"python": platform.python_version(), "platform": platform.platform(), "cpu": Q4E.cpu_name(),
           "machine": platform.machine(), "sklearn": sklearn.__version__, "numpy": np.__version__,
           "pandas": pd.__version__,
           "threadpools_inside_timing": [{k: lib.get(k) for k in ("user_api", "internal_api", "num_threads", "version")}
                                         for lib in tp_inside]}
    tim.to_csv(out_dir / "q5d_timing_raw.csv", index=False, float_format="%.9g")
    pd.DataFrame(ind_rows).to_csv(out_dir / "q5d_complexity_indicators.csv", index=False)
    pd.DataFrame(warn_rows).to_csv(out_dir / "q5d_warnings.csv", index=False)
    return raw_sha, env


# ---- scoring (from saved files only) -----------------------------------------------------------------------
def minmax(x, invert=False):
    x = np.asarray(x, dtype=float)
    lo, hi = x.min(), x.max()
    if hi - lo == 0:
        return np.full_like(x, 0.5)
    s = (x - lo) / (hi - lo)
    return 1 - s if invert else s


def rank(crit, w):
    tot = crit[[f"score_{c}" for c in CRITERIA]].to_numpy() @ np.asarray(w)
    rows = list(zip(crit.candidate_id, tot, crit.clean_macro_f1, crit.predict_median_s))

    def cmp(a, b):
        if abs(a[1] - b[1]) > TOL:
            return -1 if a[1] > b[1] else 1
        if a[2] != b[2]:
            return -1 if a[2] > b[2] else 1
        if a[3] != b[3]:
            return -1 if a[3] < b[3] else 1
        return -1 if a[0] < b[0] else (1 if a[0] > b[0] else 0)
    ordered = sorted(rows, key=functools.cmp_to_key(cmp))
    return ordered, dict(zip(crit.candidate_id, tot))


def scenarios_list():
    out = list(SCENARIOS)
    base = np.array(SCENARIOS[0][1])
    for i, c in enumerate(CRITERIA):
        for d in (+0.10, -0.10):
            new = base[i] + d
            if not 0 <= new <= 1:
                continue
            w = base * (1 - new) / (1 - base[i])
            w[i] = new
            out.append((f"baseline_{c}_{'plus' if d > 0 else 'minus'}10", list(w)))
    return out


def score(src_dir, out_dir, sc):
    tim = pd.read_csv(src_dir / "q5d_timing_raw.csv")
    ind = pd.read_csv(src_dir / "q5d_complexity_indicators.csv")
    summ = []
    for (ph, m), g in tim[tim.phase.isin(["fit", "predict"])].groupby(["phase", "model"], sort=False):
        s = g.seconds.to_numpy()
        q1, med, q3 = np.percentile(s, [25, 50, 75])
        summ.append({"phase": ph, "model": m, "candidate_id": g.candidate_id.iloc[0], "n": len(s), "median_s": med,
                     "q1_s": q1, "q3_s": q3, "iqr_s": q3 - q1, "min_s": s.min(), "max_s": s.max(),
                     "median_ms": med * 1e3, "iqr_ms": (q3 - q1) * 1e3, "n_rows": int(g.n_rows.iloc[0])})
    tsum = pd.DataFrame(summ)
    rows = []
    for m in MODELS:
        cid = EXPECTED[m][0]
        s = sc[sc.candidate_id == cid].set_index("level_pct").macro_f1
        fit = tsum[(tsum.model == m) & (tsum.phase == "fit")].iloc[0]
        prd = tsum[(tsum.model == m) & (tsum.phase == "predict")].iloc[0]
        i = ind[ind.model == m].iloc[0]
        rows.append({"model": m, "candidate_id": cid, "clean_macro_f1": s[0], "macro_f1_10pct": s[10],
                     "macro_f1_25pct": s[25], "macro_f1_50pct": s[50],
                     "robustness_mean_macro_f1": (s[10] + s[25] + s[50]) / 3,
                     "fit_median_s": fit.median_s, "fit_iqr_s": fit.iqr_s,
                     "predict_median_s": prd.median_s, "predict_iqr_s": prd.iqr_s,
                     "interpretability_score": INTERPRETABILITY[m][0], "interpretability_rationale": INTERPRETABILITY[m][1],
                     "custom_transform": int(i.custom_transform), "custom_transform_evidence": i.custom_transform_evidence,
                     "stores_training_samples": int(i.stores_training_samples),
                     "stores_training_samples_evidence": i.stores_training_samples_evidence,
                     "complexity_score": 1 - 0.5 * i.custom_transform - 0.5 * i.stores_training_samples,
                     "clean_note": ("Q5(c): LR - GB = +0.0271, 95% CI [-0.0060, +0.0600] (this pair only; not a "
                                    "weighted criterion)") if m in ("logreg", "gradient_boosting") else ""})
    crit = pd.DataFrame(rows)
    crit["score_clean"] = minmax(crit.clean_macro_f1)
    crit["score_robustness"] = minmax(crit.robustness_mean_macro_f1)
    crit["score_interpretability"] = crit.interpretability_score
    crit["score_fit_time"] = minmax(np.log(crit.fit_median_s), invert=True)
    crit["score_predict_time"] = minmax(np.log(crit.predict_median_s), invert=True)
    crit["score_cost"] = (crit.score_fit_time + crit.score_predict_time) / 2
    crit["score_complexity"] = crit.complexity_score

    scen_rows, rank_rows = [], []
    scen = scenarios_list()
    base_first, base_w = None, np.array(SCENARIOS[0][1])
    for name, w in scen:
        w = np.asarray(w, dtype=float)
        check(f"weights sum to 1 and are non-negative: {name}", abs(w.sum() - 1) <= TOL and (w >= 0).all(),
              np.round(w, 4).tolist())
        ordered, tot = rank(crit, w)
        for k, (cid, t, _, _) in enumerate(ordered, start=1):
            rank_rows.append({"scenario": name, "rank": k, "candidate_id": cid, "total": t})
        first, second = ordered[0][0], ordered[1][0]
        if name == "baseline":
            base_first = first
        changed = first != base_first
        expl = ""
        if changed:
            a = crit.set_index("candidate_id").loc[first]
            b = crit.set_index("candidate_id").loc[base_first]
            terms = {c: (w[j] - base_w[j]) * (a[f"score_{c}"] - b[f"score_{c}"]) for j, c in enumerate(CRITERIA)}
            top = max(terms, key=terms.get)
            expl = (f"{top} (weight change x score gap vs baseline winner = {terms[top]:+.4f}; "
                    + ", ".join(f"{c} {v:+.4f}" for c, v in terms.items()) + ")")
        scen_rows.append({"scenario": name, **{f"w_{c}": w[j] for j, c in enumerate(CRITERIA)},
                          "first": first, "first_total": ordered[0][1], "second": second,
                          "second_total": ordered[1][1], "gap_first_second": ordered[0][1] - ordered[1][1],
                          "tie_rule_used": abs(ordered[0][1] - ordered[1][1]) <= TOL,
                          "first_changed_vs_baseline": changed, "explained_by": expl})
    scen_df, rank_df = pd.DataFrame(scen_rows), pd.DataFrame(rank_rows)
    _, base_tot = rank(crit, base_w)
    crit["total_baseline"] = crit.candidate_id.map(base_tot)
    crit["rank_baseline"] = crit.candidate_id.map(
        rank_df[rank_df.scenario == "baseline"].set_index("candidate_id")["rank"])
    crit = crit.sort_values("rank_baseline").reset_index(drop=True)

    check("criteria table: 7 candidates x 5 criteria, all scores in [0, 1]",
          len(crit) == 7 and sorted(crit.model) == sorted(MODELS)
          and all(crit[f"score_{c}"].between(0, 1).all() and crit[f"score_{c}"].notna().all() for c in CRITERIA), len(crit))
    check("scenario tables: 15 scenarios (5 named + 10 one-axis +-10 pp), 7 ranks each",
          len(scen_df) == 15 and len(rank_df) == 15 * 7, len(scen_df))
    check("timing summary: fit n=5 and predict n=30 for every model",
          set(tsum[tsum.phase == "fit"].n) == {N_FIT} and set(tsum[tsum.phase == "predict"].n) == {N_PRED}, "")

    tsum.to_csv(out_dir / "q5d_timing_summary.csv", index=False, float_format="%.9g")
    crit.to_csv(out_dir / "q5d_criteria.csv", index=False)
    scen_df.to_csv(out_dir / "q5d_scenarios.csv", index=False)
    rank_df.to_csv(out_dir / "q5d_scenario_rankings.csv", index=False)
    return crit, scen_df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--source-dir", default=str(C.OUT_DIR), help="root of q5a/, q5b/, q5c/ (default outputs)")
    ap.add_argument("--from-timing", default=None, help="score only, from this directory's saved timing files")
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
    pd.DataFrame(checks).to_csv(out_dir / "q5d_checks.csv", index=False)
    if status:
        print(f"wrote {out_dir / 'q5d_checks.csv'} (failed run)")
    return status


def run(out_dir, args):
    cands, sc, pr, q5c = load_sources()
    score_only = args.from_timing is not None
    if score_only:
        tdir = Path(args.from_timing).resolve()
        check("score-only: output directory differs from the timing directory", tdir != out_dir, rel(tdir))
        env_src = json.loads((tdir / "q5d_manifest.json").read_text())
        raw_sha, env = env_src["inputs_sha256"]["raw_zip"]["sha256"], env_src["environment"]
    else:
        raw_sha, env = timing_run(out_dir, cands, pr)
        tdir = out_dir
    crit, scen = score(tdir, out_dir, sc)

    if score_only:
        same = {f: filecmp.cmp(tdir / f, out_dir / f, shallow=False)
                for f in ("q5d_timing_summary.csv", "q5d_criteria.csv", "q5d_scenarios.csv", "q5d_scenario_rankings.csv")}
        check("score-only: tables recomputed from the saved timings == saved tables", all(same.values()), same,
              source=rel(tdir))

    P = paths()
    manifest = {
        "question": "Q5(d) multi-criteria selection and weight sensitivity of the seven frozen finalists (task 24)",
        "command": "python scripts/q5d_selection.py"
                   + ("" if out_dir == DEFAULT_OUT.resolve() else f" --out-dir {args.out_dir}")
                   + ("" if SRC == C.OUT_DIR.resolve() else f" --source-dir {args.source_dir}")
                   + (f" --from-timing {args.from_timing}" if score_only else ""),
        "mode": "score_only_from_saved_timing" if score_only else "full_run",
        "candidates": {m: {"candidate_id": cands[m]["candidate_id"], "params": cands[m]["params"],
                           "preprocessing_profile": cands[m]["preprocessing"]["profile"]} for m in MODELS},
        "criteria": {
            "clean": {"raw": "Q5(b) level-0 validation Macro-F1", "direction": "higher is better",
                      "normalisation": "min-max over the 7 candidates",
                      "note": "Q5(c) LR - GB +0.0271, 95% CI [-0.0060, +0.0600]; pair-specific, not weighted"},
            "robustness": {"raw": "mean of Q5(b) 10/25/50 % validation Macro-F1 (equal weights)",
                           "direction": "higher is better", "normalisation": "min-max over the 7 candidates"},
            "interpretability": {"raw": "ordinal rubric", "values": {m: v[0] for m, v in INTERPRETABILITY.items()},
                                 "normalisation": "used directly"},
            "cost": {"raw": "median fit seconds (5 fits) and median predict seconds (30 calls, 885 rows)",
                     "direction": "lower time is better",
                     "normalisation": "log(median), inverse min-max per component; cost = mean of the two"},
            "complexity": {"raw": "1 - 0.5*custom_transform - 0.5*stores_training_samples", "direction": "higher = easier",
                           "normalisation": "used directly",
                           "indicators": "read from the fitted pipelines (FunctionTransformer step; "
                                         "KNeighborsClassifier._fit_X)"},
            "constant_column_rule": "all seven values equal -> 0.5 for every candidate"},
        "weights": {name: dict(zip(CRITERIA, [float(x) for x in w])) for name, w in scenarios_list()},
        "one_axis_rule": "baseline weight of one criterion +-0.10; the other four rescaled in proportion to sum to 1",
        "tie_rule": "totals within 1e-12 -> higher clean Macro-F1, then lower median predict time, then alphabetical candidate_id",
        "baseline_selected": crit.candidate_id.iloc[0],
        "timing_protocol": {"threadpool_limits": 1, "fit_reps": N_FIT, "predict_warmup": N_WARM, "predict_reps": N_PRED,
                            "fit_rows": N_TRAIN, "predict_rows": N_VAL, "clock": "time.perf_counter",
                            "order": "model order rotated by one position per repetition",
                            "excluded": "data loading, pipeline construction, metric computation",
                            "included": "preprocessing fit and transform inside Pipeline.fit / Pipeline.predict",
                            "predict_with": "the 5th (last) fitted pipeline of each model",
                            "gc": "gc.collect() before, gc.disable() during each timed call"},
        "rows": {"parsed_splits": ["train", "val"], "final_test": "inputs and labels not parsed; test row_ids "
                                                                 "only for the disjointness check"},
        "inputs_sha256": {
            "raw_zip": {"path": "data/raw/" + C.SOURCES["student"]["zip_name"], "sha256": raw_sha},
            "student_splits.csv": {"path": rel(SPLITS), "sha256": sha256_file(SPLITS),
                                   "note": "byte-level integrity digest; row_id/split/cv_fold for all rows, "
                                           "Target only on train/val lines"},
            **{k: {"path": rel(v), "sha256": sha256_file(v)} for k, v in P.items()},
            "selection_files": {cands[m]["sources"]["selection"]["path"]: cands[m]["sources"]["selection"]["sha256"]
                                for m in MODELS},
            "code_reused": {f: sha256_file(ROOT / f) for f in ("scripts/q2b_tuning.py",
                                                                "scripts/q4e_validation_importance.py",
                                                                "scripts/q5b_robustness.py", "ceng463/preprocess.py")},
            **({"timing_source": {"path": rel(tdir / "q5d_timing_raw.csv"),
                                  "sha256": sha256_file(tdir / "q5d_timing_raw.csv")}} if score_only else {}),
        },
        "environment": env,
        "n_checks": len(checks), "n_failed": 0,
    }
    (out_dir / "q5d_manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    with pd.option_context("display.width", 220, "display.precision", 4):
        print("\n", crit[["candidate_id", "clean_macro_f1", "robustness_mean_macro_f1", "fit_median_s",
                          "predict_median_s", "score_clean", "score_robustness", "score_interpretability",
                          "score_cost", "score_complexity", "total_baseline", "rank_baseline"]].to_string(index=False))
        print("\n", scen[["scenario", "first", "second", "gap_first_second", "first_changed_vs_baseline"]].to_string(index=False))
    print(f"\n{len(checks)} checks, 0 failed -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
