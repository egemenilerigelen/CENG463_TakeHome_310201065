"""Q5(e) student final evaluation of the seven frozen candidates: rehearsal and final modes (task 25 + fix).

Everything is read from the freeze record outputs/q5e/q5e_frozen_manifest.json: candidate ids and
parameters, the 24 input columns in order, the class order, the seed, the estimator factory
(scripts.q5b_robustness.build), the decision and probability methods, the reporting contract and every
source / code SHA-256.

    rehearsal   fit on the 2,654 train rows, evaluate on the 885 validation rows -> outputs/q5e_rehearsal
                (or --out-dir; the directory must be new or empty). Level-0 predictions are tied to
                outputs/q5b/q5b_predictions.csv (row_id, y_true, class, aligned probabilities within 1e-12).
                Test inputs and labels are never parsed; test row_ids are used only for disjointness and counts.
                Controlled copies of the freeze record (--frozen-manifest) are accepted for stop checks.
    final       fit on the 3,539 train+validation rows, evaluate on the 885 test rows. Accepted only with
                --confirm-final-test, the canonical freeze file with the approved SHA-256 and the canonical
                output directory outputs/q5e_final, which must not exist yet. The directory is reserved
                atomically (os.mkdir) after every pre-data check and before the raw archive is parsed; after
                that point any failure keeps the directory and its records, and the script never retries.

Order of checks (no data line is parsed before step 5):
    1. preflight: mode, opt-in, freeze path + SHA-256, output directory          (no data loaded)
    2. freeze record: 26 source / code / data SHA-256 values, project raw pin
    3. contract: candidates == Q5(a) manifest, selection == Q5(d) baseline rank 1, probability method and
       reporting contract (zero_division, OvR/macro AUC, class and confusion-matrix order, table order)
    4. membership (row_id/split/cv_fold only): unique ids, split counts, disjointness, and the full
       row_id -> split, cv_fold mapping == the approved canonical membership; final split plan from metadata
    5. [final: reserve the output directory], raw archive SHA-256 and read, parse only the mode's splits

Common path for both modes: one fit per candidate, Pipeline.predict and class-order-aligned predict_proba
on the evaluation rows, predictions written, then every metric recomputed from the written prediction file
following the frozen reporting contract. The prediction file is written with %.17g and read back with
float_precision="round_trip", so every probability is recovered bit for bit (the default fast parser can
move a value by one ulp, which can merge or swap adjacent scores of different students and change the AUC).

Usage:
    python scripts/q5e_final.py --mode rehearsal [--out-dir DIR] [--frozen-manifest PATH]
    python scripts/q5e_final.py --mode final --confirm-final-test        (not run in task 25)
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
import traceback
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from ceng463 import config as C  # noqa: E402
import q4e_validation_importance as Q4E  # noqa: E402  (train/val/test line parser, prep check, cpu name)
import q5b_robustness as Q5B  # noqa: E402  (frozen estimator factory build())

CANONICAL_FREEZE = (C.OUT_DIR / "q5e" / "q5e_frozen_manifest.json").resolve()
APPROVED_FREEZE_SHA256 = "58301195c3aea56cd589b1d5593d69c50ed85171f6e03423d8e47c94e22f6f5c"
CANONICAL_FINAL_DIR = "outputs/q5e_final"
Q5A_MANIFEST = "outputs/q5a/q5a_candidate_manifest.json"
Q5D_CRITERIA = "outputs/q5d/q5d_criteria.csv"
TOL = 1e-12
SPLIT_ORDER = ["train", "val", "test"]

# Values this implementation supports; the freeze record must match them before any fit.
CONTRACT = {
    ("evaluation", "estimator_factory"): "scripts.q5b_robustness.build",
    ("evaluation", "decision_method"): "Pipeline.predict",
    ("evaluation", "probability_method"): "Pipeline.predict_proba, aligned to class_order",
    ("evaluation", "fits_per_candidate_per_mode"): 1,
    ("evaluation", "rehearsal", "fit_splits"): ["train"],
    ("evaluation", "rehearsal", "eval_split"): "val",
    ("evaluation", "rehearsal", "reference_level_pct"): 0,
    ("evaluation", "final", "fit_splits"): ["train", "val"],
    ("evaluation", "final", "eval_split"): "test",
    ("evaluation", "final", "evaluation_passes"): 1,
    ("evaluation", "final", "output_dir"): CANONICAL_FINAL_DIR,
    ("selection_rule", "scenario"): "baseline",
    ("reporting", "primary_metric"): "macro_f1",
    ("reporting", "overall_metrics"): ["macro_f1", "accuracy", "macro_ovr_roc_auc"],
    ("reporting", "per_class_metrics"): ["precision", "recall", "f1", "support"],
    ("reporting", "confusion_matrix", "rows"): "true",
    ("reporting", "confusion_matrix", "columns"): "predicted",
    ("reporting", "zero_division"): 0,
    ("reporting", "auc", "multi_class"): "ovr",
    ("reporting", "auc", "average"): "macro",
    ("reporting", "auc", "score_source"): "class-order-aligned probabilities",
    ("reporting", "candidate_table_order"): "Q5(d) baseline rank",
}

checks = []


class CheckFailed(Exception):
    pass


class Refused(Exception):
    """Preflight refusal: nothing was read beyond the freeze record's metadata."""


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


def sha256_ids(ids):
    return hashlib.sha256(np.asarray(sorted(ids), dtype=np.int64).tobytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def resolve(p):
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def proba_cols(classes):
    return [f"p_{c}" for c in classes]


def dig(d, keys):
    for k in keys:
        d = d[k]
    return d


# ---- 1. preflight (no data) ---------------------------------------------------------------------------------
def preflight(mode, frozen_manifest, out_dir_arg, confirm, canonical_freeze=CANONICAL_FREEZE,
              approved_sha=APPROVED_FREEZE_SHA256):
    """Decide whether the run may start. Reads only the freeze record; loads no data and creates nothing."""
    fz_path = Path(frozen_manifest).resolve()
    fz_sha = sha256_file(fz_path)
    approved = fz_path == Path(canonical_freeze).resolve() and fz_sha == approved_sha
    fz = json.loads(fz_path.read_text())
    cfg = fz["evaluation"][mode]
    if mode == "final":
        if not confirm:
            raise Refused("final mode needs --confirm-final-test for the single final pass")
        if fz_path != Path(canonical_freeze).resolve():
            raise Refused(f"final mode accepts only the canonical freeze file {rel(canonical_freeze)}, got {rel(fz_path)}")
        if fz_sha != approved_sha:
            raise Refused(f"freeze SHA-256 {fz_sha[:16]}... != approved {approved_sha[:16]}...")
        if cfg.get("output_dir") != CANONICAL_FINAL_DIR:
            raise Refused(f"freeze final output_dir {cfg.get('output_dir')} != {CANONICAL_FINAL_DIR}")
        out_dir = resolve(CANONICAL_FINAL_DIR).resolve()
        if out_dir_arg is not None and Path(out_dir_arg).resolve() != out_dir:
            raise Refused(f"final mode writes only to {CANONICAL_FINAL_DIR}, got --out-dir {out_dir_arg}")
        if out_dir.exists():
            raise Refused(f"{rel(out_dir)} already exists (single pass; it is never reused)")
    else:
        out_dir = (Path(out_dir_arg) if out_dir_arg else resolve(cfg["output_dir"])).resolve()
        if out_dir.exists() and any(out_dir.iterdir()):
            raise Refused(f"{rel(out_dir)} already holds outputs; choose a new or empty directory")
    return {"mode": mode, "fz": fz, "fz_path": fz_path, "fz_sha256": fz_sha, "approved_freeze": approved,
            "cfg": cfg, "out_dir": out_dir}


def reserve_final_dir(out_dir):
    """Atomic reservation of the final output directory; a second attempt fails because it exists."""
    try:
        os.mkdir(out_dir)
    except FileExistsError:
        raise Refused(f"{rel(out_dir)} already exists (reserved by an earlier final attempt)") from None


# ---- 2. freeze record ---------------------------------------------------------------------------------------
def verify_freeze(fz, fz_path):
    src = rel(fz_path)
    cands = fz["candidates"]
    ids = [c["candidate_id"] for c in cands]
    check("freeze: seven candidates with unique ids; selected id among them",
          len(cands) == 7 and len(set(ids)) == 7 and fz["selected_candidate_id"] in ids, ids, source=src)
    d = fz["data"]
    check("freeze: 24 input columns == project allowed inputs, in order", d["feature_columns"] == list(C.FEATURES_MAIN)
          and len(d["feature_columns"]) == 24, len(d["feature_columns"]), source=src)
    check("freeze: class order, seed, target and row identity", d["class_order"] == list(C.CLASS_ORDER)
          and d["seed"] == C.SEED and d["target_column"] == C.TARGET and d["row_identity"] == "row_id",
          f"{d['class_order']} seed={d['seed']}", source=src)
    sha = fz["inputs_sha256"]
    groups = [("decision_sources", sha["decision_sources"]), ("candidate_selection_files", sha["candidate_selection_files"]),
              ("code", sha["code"]), ("rehearsal_reference", {sha["rehearsal_reference"]["path"]: sha["rehearsal_reference"]["sha256"]}),
              ("raw_archive", {d["raw_archive"]["path"]: d["raw_archive"]["sha256"]}),
              ("membership", {d["membership"]["path"]: d["membership"]["sha256"]})]
    n = 0
    for g, mp in groups:
        for path, want in mp.items():
            got = sha256_file(resolve(path))
            check(f"freeze: SHA-256 of {g} file", got == want, f"{got[:16]}... expected {want[:16]}...",
                  "freeze", rel(resolve(path)))
            n += 1
    check("freeze: raw archive hash == project pin", d["raw_archive"]["sha256"] == C.SOURCES["student"]["zip_sha256"],
          "", "freeze", d["raw_archive"]["path"])
    return n


# ---- 3. contract (before any fit) ---------------------------------------------------------------------------
def verify_contract(fz, fz_path):
    src = rel(fz_path)
    for keys, want in CONTRACT.items():
        try:
            got = dig(fz, keys)
        except (KeyError, TypeError):
            got = "<missing>"
        check(f"contract: {'.'.join(keys)} == supported value", got == want, f"{got!r}", "contract", src)
    order = dig(fz, ("reporting", "confusion_matrix", "order"))
    check("contract: confusion-matrix order == class order", order == fz["data"]["class_order"], order, "contract", src)

    dec = fz["inputs_sha256"]["decision_sources"]
    check("contract: Q5(a) manifest and Q5(d) criteria are hash-pinned decision sources",
          Q5A_MANIFEST in dec and Q5D_CRITERIA in dec, "", "contract", src)
    q5a = {c["candidate_id"]: c for c in json.loads(resolve(Q5A_MANIFEST).read_text())["candidates"]}
    check("contract: candidate ids == Q5(a) manifest", set(q5a) == {c["candidate_id"] for c in fz["candidates"]},
          sorted(q5a), "contract", Q5A_MANIFEST)
    for c in fz["candidates"]:
        a = q5a[c["candidate_id"]]
        diff = [k for k in ("model", "params", "preprocessing", "frozen_in") if a.get(k) != c.get(k)]
        check("contract: candidate model, parameters and preprocessing == Q5(a) manifest", not diff,
              f"differs: {diff}" if diff else "", c["candidate_id"], Q5A_MANIFEST)
    crit = pd.read_csv(resolve(Q5D_CRITERIA)).set_index("candidate_id")
    check("contract: Q5(d) candidate set == freeze candidates", set(crit.index) == set(q5a), sorted(crit.index),
          "contract", Q5D_CRITERIA)
    first = crit.rank_baseline.idxmin()
    second = crit.rank_baseline.sort_values().index[1]
    sr = fz["selection_rule"]
    check("contract: selected id == Q5(d) baseline rank 1, runner-up and scores == Q5(d) table",
          fz["selected_candidate_id"] == first and sr["runner_up_candidate_id"] == second
          and abs(sr["selected_weighted_score"] - crit.total_baseline[first]) <= TOL
          and abs(sr["runner_up_weighted_score"] - crit.total_baseline[second]) <= TOL,
          f"selected={fz['selected_candidate_id']} rank1={first}", "contract", Q5D_CRITERIA)
    return crit.rank_baseline


# ---- 4. membership (metadata only) --------------------------------------------------------------------------
def read_membership_prefix(path):
    """row_id/split/cv_fold for every row (text before the third comma; Target is not split)."""
    rows = []
    with open(path, newline="") as f:
        header = f.readline().rstrip("\r\n")
        check("membership: header", header == "row_id,split,cv_fold,Target", header, "membership", rel(path))
        for line in f:
            line = line.rstrip("\r\n")
            if line:
                rid, split, fold, _rest = line.split(",", 3)
                rows.append((int(rid), split, int(fold)))
    return pd.DataFrame(rows, columns=["row_id", "split", "cv_fold"])


def check_membership(mem, counts, path):
    dup = mem.row_id[mem.row_id.duplicated(keep=False)]
    check("membership: row_id unique", dup.empty, f"duplicated={sorted(set(dup))[:10]}", "membership", rel(path))
    got = mem.split.value_counts().to_dict()
    check("membership: split counts == freeze (train 2,654 / val 885 / test 885)",
          got == counts, got, "membership", rel(path))
    sets = {s: set(mem.row_id[mem.split == s]) for s in counts}
    check("membership: train / val / test row_ids disjoint",
          not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"]),
          "", "membership", rel(path))
    return sets


def canonical_membership(canonical_freeze=CANONICAL_FREEZE, approved_sha=APPROVED_FREEZE_SHA256):
    cf = Path(canonical_freeze)
    check("canonical freeze: SHA-256 == approved", sha256_file(cf) == approved_sha, "", "canonical", rel(cf))
    m = json.loads(cf.read_text())["data"]["membership"]
    p = resolve(m["path"])
    check("canonical membership: SHA-256 == approved freeze", sha256_file(p) == m["sha256"], "", "canonical", rel(p))
    return read_membership_prefix(p), p


def check_canonical_mapping(mem, path, canon, canon_path):
    a = mem.sort_values("row_id").reset_index(drop=True)
    b = canon.sort_values("row_id").reset_index(drop=True)
    same_ids = len(a) == len(b) and np.array_equal(a.row_id.to_numpy(), b.row_id.to_numpy())
    if same_ids:
        bad = a[(a.split != b.split) | (a.cv_fold != b.cv_fold)]
        detail = f"{len(bad)} rows differ, e.g. " + "; ".join(
            f"{r} {b.split[i]}->{a.split[i]}" for i, r in zip(bad.index[:4], bad.row_id[:4]))
    else:
        bad, detail = [None], "row_id sets differ"
    check("membership: row_id -> split, cv_fold == approved canonical membership (before any parsing)",
          same_ids and len(bad) == 0, detail if len(bad) else f"{len(a)} rows identical",
          "membership", f"{rel(path)} vs {rel(canon_path)}")


def split_plan(mem, cfg):
    """Pure: fit and evaluation row_ids of a mode from membership metadata alone."""
    fit_ids = np.sort(mem.row_id[mem.split.isin(cfg["fit_splits"])].to_numpy())
    eval_ids = np.sort(mem.row_id[mem.split == cfg["eval_split"]].to_numpy())
    return fit_ids, eval_ids


def check_plan(fit_ids, eval_ids, cfg, mode, path):
    check(f"mode {mode}: split plan from metadata: fit {'+'.join(cfg['fit_splits'])} = {cfg['fit_rows']}, "
          f"eval {cfg['eval_split']} = {cfg['eval_rows']}, disjoint",
          len(fit_ids) == cfg["fit_rows"] and len(eval_ids) == cfg["eval_rows"]
          and not set(fit_ids) & set(eval_ids) and cfg["eval_split"] not in cfg["fit_splits"],
          f"fit={len(fit_ids)} eval={len(eval_ids)}", "membership", rel(path))
    if mode == "rehearsal":
        check("rehearsal: test split is neither fitted nor evaluated",
              "test" not in cfg["fit_splits"] and cfg["eval_split"] != "test", "", "membership", rel(path))


def read_raw(path, want):
    got = sha256_file(path)
    check("raw archive: SHA-256 before parsing", got == want, got[:16], "raw", rel(path))
    with zipfile.ZipFile(path) as zf:
        return zf.read(C.SOURCES["student"]["member"])


# ---- common evaluation path ---------------------------------------------------------------------------------
def aligned_proba(pipe, X, classes):
    order = [list(pipe.classes_).index(c) for c in classes]
    return pipe.predict_proba(X)[:, order]


def fit_and_predict(frames, cfg, cands, classes, features, mode, fit_ids=None, eval_ids=None):
    """Combine the parsed splits, one fit per candidate, predictions on the evaluation split."""
    fit_splits, eval_split = cfg["fit_splits"], cfg["eval_split"]
    fit = pd.concat([frames[s] for s in fit_splits]).sort_index()
    ev = frames[eval_split].sort_index()
    Xfit, yfit = fit[features], fit[C.TARGET]
    Xev, yev, ev_ids = ev[features], ev[C.TARGET].to_numpy(), ev.row_id.to_numpy()
    check("fit and evaluation rows disjoint; sizes match the freeze"
          + ("; ids == metadata split plan" if fit_ids is not None else ""),
          not set(fit.row_id) & set(ev.row_id) and len(fit) == cfg["fit_rows"] and len(ev) == cfg["eval_rows"]
          and (fit_ids is None or (np.array_equal(np.sort(fit.row_id.to_numpy()), fit_ids)
                                   and np.array_equal(np.sort(ev_ids), eval_ids))),
          f"fit={len(fit)} eval={len(ev)}")
    pc = proba_cols(classes)
    preds, fit_log = [], []
    for c in cands:
        cid = c["candidate_id"]
        pipe = Q5B.build(c["model"], c["params"])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pipe.fit(Xfit, yfit)
            yp = pipe.predict(Xev)
            P = aligned_proba(pipe, Xev, classes)
        prep_ok = Q5B.prep_from_train(c["model"], pipe, Xfit)
        check("fit: freeze fit rows only, 24 inputs, preprocessing learned from the fit rows",
              np.array_equal(Xfit.index.to_numpy(), np.sort(fit.row_id.to_numpy())) and pipe.n_features_in_ == 24
              and prep_ok, f"n_fit={len(Xfit)}", cid)
        check("probabilities: finite, in [0, 1], rows sum to 1, predict == argmax",
              np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all() and np.allclose(P.sum(1), 1, atol=1e-9)
              and (np.array(classes)[P.argmax(1)] == yp).all(), "", cid)
        preds.append(pd.DataFrame({"candidate_id": cid, "row_id": ev_ids, "y_true": yev, "y_pred": yp,
                                   **{pc[j]: P[:, j] for j in range(len(classes))}}))
        fit_log.append({"mode": mode, "candidate_id": cid, "model": c["model"], "params": json.dumps(c["params"]),
                        "fit_splits": "+".join(fit_splits), "n_fit": len(Xfit), "fit_row_ids_sha256": sha256_ids(fit.row_id),
                        "eval_split": eval_split, "n_eval": len(ev), "eval_row_ids_sha256": sha256_ids(ev_ids),
                        "prep_learned_from_fit_rows": prep_ok, "n_warnings": len(w),
                        "warning_kinds": "; ".join(sorted({f"{x.category.__name__}: {str(x.message)[:60]}" for x in w}))})
    pred = pd.concat(preds, ignore_index=True)
    check("predictions: 7 candidates x eval rows, each candidate covers every eval row_id once",
          len(pred) == len(cands) * len(ev) and pred.groupby("candidate_id").row_id.apply(
              lambda s: s.is_unique and set(s) == set(ev_ids)).all(), len(pred))
    return pred, fit_log, fit, ev


def metrics_from_predictions(pred, cands, classes, rep):
    zd, auc, order = rep["zero_division"], rep["auc"], rep["confusion_matrix"]["order"]
    pc = proba_cols(classes)
    met, per, cm_rows = [], [], []
    for c in cands:
        cid = c["candidate_id"]
        s = pred[pred.candidate_id == cid]
        y, p, P = s.y_true.to_numpy(), s.y_pred.to_numpy(), s[pc].to_numpy()
        pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=classes, zero_division=zd)
        met.append({"candidate_id": cid, "model": c["model"], "n_eval": len(s),
                    "macro_f1": f1_score(y, p, labels=classes, average="macro", zero_division=zd),
                    "accuracy": accuracy_score(y, p),
                    "macro_ovr_roc_auc": roc_auc_score(y, P, multi_class=auc["multi_class"], average=auc["average"],
                                                       labels=classes)})
        for j, cl in enumerate(classes):
            per.append({"candidate_id": cid, "class": cl, "precision": pr[j], "recall": rc[j], "f1": f1[j],
                        "support": int(sup[j]), "n_predicted": int((p == cl).sum())})
        cm = confusion_matrix(y, p, labels=order)
        for i, t in enumerate(order):
            for j, q in enumerate(order):
                cm_rows.append({"candidate_id": cid, "true": t, "predicted": q, "count": int(cm[i, j])})
    return pd.DataFrame(met), pd.DataFrame(per), pd.DataFrame(cm_rows)


def score_and_write(pred, fit_log, fit, ev, cands, classes, rep, rank, selected, mode, out_dir):
    pred.to_csv(out_dir / "q5e_predictions.csv", index=False, float_format="%.17g")
    saved = pd.read_csv(out_dir / "q5e_predictions.csv", float_precision="round_trip")   # exact %.17g read-back
    met, per, cm = metrics_from_predictions(saved, cands, classes, rep)
    met_mem, per_mem, cm_mem = metrics_from_predictions(pred, cands, classes, rep)
    dmax = max(float(np.abs(met[k] - met_mem[k]).max()) for k in ("macro_f1", "accuracy", "macro_ovr_roc_auc"))
    check("metrics recomputed from the written prediction file == in-memory metrics (1e-12)",
          dmax <= TOL and cm["count"].equals(cm_mem["count"])
          and np.allclose(per[["precision", "recall", "f1"]], per_mem[["precision", "recall", "f1"]], rtol=0, atol=TOL),
          f"max|d|={dmax:.1e}", source="q5e_predictions.csv (this run)")
    check("confusion matrices: counts sum to eval rows; per-class support == true counts",
          all(cm[cm.candidate_id == c["candidate_id"]]["count"].sum() == len(ev) for c in cands)
          and (per.groupby("candidate_id").support.sum() == len(ev)).all(), "")
    met["q5d_baseline_rank"] = met.candidate_id.map(rank)
    met["selected_by_pretest_freeze"] = met.candidate_id == selected
    met.insert(0, "mode", mode)
    met = met.sort_values("q5d_baseline_rank").reset_index(drop=True)
    check("candidate table: ordered by Q5(d) baseline rank; exactly one selected (frozen LR)",
          met.q5d_baseline_rank.tolist() == list(range(1, len(cands) + 1)) and met.selected_by_pretest_freeze.sum() == 1
          and met.loc[0, "candidate_id"] == selected, met.candidate_id.iloc[0], source=Q5D_CRITERIA)
    met.to_csv(out_dir / "q5e_metrics.csv", index=False)
    per.to_csv(out_dir / "q5e_per_class.csv", index=False)
    cm.to_csv(out_dir / "q5e_confusion_matrices.csv", index=False)
    pd.DataFrame(fit_log).to_csv(out_dir / "q5e_fit_log.csv", index=False)
    pd.concat([pd.DataFrame({"row_id": np.sort(fit.row_id.to_numpy()), "role": "fit"}),
               pd.DataFrame({"row_id": ev.row_id.to_numpy(), "role": "evaluate"})]).to_csv(
        out_dir / "q5e_fit_membership.csv", index=False)
    return met


# ---- driver -------------------------------------------------------------------------------------------------
def pre_data_checks(plan):
    """Steps 2-4: hashes, contract and membership; nothing beyond membership prefixes is read."""
    fz, fz_path, cfg, mode = plan["fz"], plan["fz_path"], plan["cfg"], plan["mode"]
    n_hashes = verify_freeze(fz, fz_path)
    rank = verify_contract(fz, fz_path)
    d = fz["data"]
    mpath = resolve(d["membership"]["path"])
    mem = read_membership_prefix(mpath)
    sets = check_membership(mem, d["split_counts"], mpath)
    if d["raw_archive"]["sha256"] == C.SOURCES["student"]["zip_sha256"]:
        canon, canon_path = canonical_membership()
        check_canonical_mapping(mem, mpath, canon, canon_path)
    fit_ids, eval_ids = split_plan(mem, cfg)
    check_plan(fit_ids, eval_ids, cfg, mode, mpath)
    return {"n_hashes": n_hashes, "rank": rank, "mem": mem, "sets": sets, "mpath": mpath,
            "fit_ids": fit_ids, "eval_ids": eval_ids}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mode", required=True, choices=["rehearsal", "final"])
    ap.add_argument("--out-dir", default=None, help="rehearsal: default the freeze record's output_dir")
    ap.add_argument("--frozen-manifest", default=str(CANONICAL_FREEZE))
    ap.add_argument("--confirm-final-test", action="store_true", help="required for --mode final")
    args = ap.parse_args(argv)
    try:
        plan = preflight(args.mode, args.frozen_manifest, args.out_dir, args.confirm_final_test)
    except Refused as e:
        print(f"{args.mode} mode refused: {e}", file=sys.stderr)
        return 2
    out_dir = plan["out_dir"]
    if args.mode == "rehearsal":
        out_dir.mkdir(parents=True, exist_ok=True)
    reserved = {"done": args.mode == "rehearsal"}
    status = 0
    try:
        run(args, plan, reserved)
    except CheckFailed as e:
        print(f"\nSTOP: {e}", file=sys.stderr)
        status = 1
    except Refused as e:
        print(f"final mode refused: {e}", file=sys.stderr)
        return 2
    except Exception:  # noqa: BLE001  (final: keep the reserved directory and the error, never retry)
        if not reserved["done"] or args.mode == "rehearsal":
            raise
        (out_dir / "q5e_failure.txt").write_text(traceback.format_exc())
        print(f"\nERROR after the final directory was reserved; kept {rel(out_dir)}; do not rerun", file=sys.stderr)
        status = 1
    if reserved["done"]:
        pd.DataFrame(checks).to_csv(out_dir / "q5e_checks.csv", index=False)
        if status:
            print(f"wrote {out_dir / 'q5e_checks.csv'} (failed run; no scores written)")
    elif status:
        print("final mode stopped before the output directory was reserved; nothing written, test not parsed",
              file=sys.stderr)
    return status


def run(args, plan, reserved):
    mode, fz, fz_path, cfg, out_dir = plan["mode"], plan["fz"], plan["fz_path"], plan["cfg"], plan["out_dir"]
    d, rep = fz["data"], fz["reporting"]
    classes, features, cands = d["class_order"], d["feature_columns"], fz["candidates"]
    check(f"preflight: mode {mode}, freeze {'approved canonical' if plan['approved_freeze'] else 'controlled copy'}",
          mode == "rehearsal" or plan["approved_freeze"], f"freeze sha256={plan['fz_sha256'][:16]}...", "preflight")
    pre = pre_data_checks(plan)
    mpath = pre["mpath"]

    if mode == "final":                       # reserve before the archive bytes are even read
        reserve_final_dir(out_dir)
        reserved["done"] = True
        (out_dir / "q5e_final_reservation.json").write_text(json.dumps({
            "reserved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "frozen_manifest": {"path": rel(fz_path), "sha256": plan["fz_sha256"]},
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "note": "single final pass; this directory is never reused"}, indent=2) + "\n")
    raw = read_raw(resolve(d["raw_archive"]["path"]), d["raw_archive"]["sha256"])
    Q4E.SPLITS = mpath                       # parse_split reads membership Target only on the requested lines
    parsed, frames, labels = [], {}, {}
    for s in sorted(set(cfg["fit_splits"]) | {cfg["eval_split"]}, key=SPLIT_ORDER.index):
        frames[s], labels[s] = Q4E.parse_split(raw, pre["mem"], s)
        parsed.append(s)
    del raw
    want = sorted(set(cfg["fit_splits"]) | {cfg["eval_split"]}, key=SPLIT_ORDER.index)
    check(f"{mode}: only the mode's splits parsed", parsed == want
          and (mode != "rehearsal" or parsed == ["train", "val"]), parsed, "raw")
    for s in parsed:
        f = frames[s]
        check(f"parse {s}: row_ids == membership, 24 inputs + Target, raw label == membership label",
              set(f.row_id) == pre["sets"][s] and f.row_id.is_unique
              and set(f.columns) == set(features) | {C.TARGET, "row_id"}
              and (labels[s].reindex(f.row_id).to_numpy() == f[C.TARGET].to_numpy()).all(), len(f), "membership", rel(mpath))

    pred, fit_log, fit, ev = fit_and_predict(frames, cfg, cands, classes, features, mode, pre["fit_ids"], pre["eval_ids"])

    if mode == "rehearsal":
        pc = proba_cols(classes)
        rpath = resolve(fz["inputs_sha256"]["rehearsal_reference"]["path"])
        ref = pd.read_csv(rpath)
        ref = ref[ref.level_pct == cfg["reference_level_pct"]]
        for c in cands:
            cid = c["candidate_id"]
            r = ref[ref.candidate_id == cid].sort_values("row_id").reset_index(drop=True)
            m = pred[pred.candidate_id == cid].sort_values("row_id").reset_index(drop=True)
            check("rehearsal tie: same row_ids and y_true as Q5(b) level 0",
                  len(r) == len(m) and np.array_equal(r.row_id.to_numpy(), m.row_id.to_numpy())
                  and (r.y_true.to_numpy() == m.y_true.to_numpy()).all(), f"rows={len(r)}", cid, rel(rpath))
            n_mis = int((r.y_pred.to_numpy() != m.y_pred.to_numpy()).sum())
            check("rehearsal tie: predicted classes identical to Q5(b) level 0", n_mis == 0, f"mismatches={n_mis}",
                  cid, rel(rpath))
            dp = float(np.abs(r[pc].to_numpy() - m[pc].to_numpy()).max())
            check("rehearsal tie: aligned probabilities within 1e-12 of Q5(b) level 0", dp <= TOL, f"max|d|={dp:.1e}",
                  cid, rel(rpath))
            for row in fit_log:
                if row["candidate_id"] == cid:
                    row["rehearsal_max_abs_proba_diff_vs_q5b"] = dp

    met = score_and_write(pred, fit_log, fit, ev, cands, classes, rep, pre["rank"], fz["selected_candidate_id"],
                          mode, out_dir)
    label = ("REHEARSAL on the validation split (fit = train only). Not a test-set result."
             if mode == "rehearsal" else "FINAL single pass on the held-out test split (fit = train + validation).")
    summary = {"mode": mode, "label": label, "selected_candidate_id": fz["selected_candidate_id"],
               "selected_basis": "pretest freeze (Q5(d) baseline rule)",
               "fit": {"splits": cfg["fit_splits"], "rows": len(fit)}, "evaluate": {"split": cfg["eval_split"], "rows": len(ev)},
               "table": met.drop(columns=["mode"]).to_dict("records")}
    (out_dir / "q5e_summary.json").write_text(json.dumps(summary, indent=2, default=lambda o: o.item()) + "\n")
    run_manifest = {
        "question": "Q5(e) student final evaluation script (task 25 + fix)", "mode": mode, "label": label,
        "command": f"python scripts/q5e_final.py --mode {mode}"
                   + (f" --out-dir {args.out_dir}" if args.out_dir else "")
                   + (f" --frozen-manifest {args.frozen_manifest}" if Path(args.frozen_manifest).resolve() != CANONICAL_FREEZE else "")
                   + (" --confirm-final-test" if args.confirm_final_test else ""),
        "frozen_manifest": {"path": rel(fz_path), "sha256": plan["fz_sha256"],
                            "approved_sha256": APPROVED_FREEZE_SHA256, "approved_canonical": plan["approved_freeze"]},
        "script_sha256": {"scripts/q5e_final.py": sha256_file(Path(__file__).resolve())},
        "n_freeze_hashes_verified": pre["n_hashes"], "parsed_splits": parsed,
        "test_split": ("row_ids used only for disjointness, counts and the canonical mapping; inputs and labels not parsed"
                       if mode == "rehearsal" else "parsed and evaluated once"),
        "fit_rows": len(fit), "eval_rows": len(ev), "n_predictions": len(pred),
        "outputs": ["q5e_predictions.csv", "q5e_metrics.csv", "q5e_per_class.csv", "q5e_confusion_matrices.csv",
                    "q5e_fit_log.csv", "q5e_fit_membership.csv", "q5e_summary.json", "q5e_checks.csv",
                    "q5e_run_manifest.json"] + (["q5e_final_reservation.json"] if mode == "final" else []),
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "cpu": Q4E.cpu_name(),
                        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "n_checks": len(checks), "n_failed": 0,
    }
    (out_dir / "q5e_run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    with pd.option_context("display.width", 200, "display.precision", 4):
        print("\n", met[["q5d_baseline_rank", "candidate_id", "macro_f1", "accuracy", "macro_ovr_roc_auc",
                         "selected_by_pretest_freeze"]].to_string(index=False))
    print(f"\n[{mode}] {len(checks)} checks, 0 failed; {len(pred)} predictions -> {out_dir}")


if __name__ == "__main__":
    sys.exit(main())
